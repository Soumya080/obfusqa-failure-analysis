"""Run one model through all conditions. One model per process (GPU memory is freed on exit).

    python -m agent.run --model qwen                 # all conditions
    python -m agent.run --model qwen --conds C0,C3   # a subset
    python -m agent.run --model qwen --limit 10      # smoke test on 10 items

Conditions (PREREGISTRATION_v2.md, section 4):
    C0   closed-book, greedy, with answer confidence (mean token log-prob)     all 4 variants
    C0S  closed-book, 5 samples at T=0.7 (robust 'knows' definition)          BASE only
    C1   adaptive agent: decides whether / what to search (per template)       all 4 variants
    C2   forced retrieval, query = the question it is answering                 all 4 variants
    C3   forced retrieval, query = the BASE question, answer the variant       NEI, DI, CO

Outputs: <output_dir>/runs/<model>/<cond>[_<template>].jsonl, one record per (item, variant[, sample]).
Resumable: records already on disk are skipped, so a Colab disconnect costs at most one chunk.
"""
import argparse
import time
from pathlib import Path

from src.score import contains_gold, exact_match
from src.utils import append_jsonl, read_df, read_jsonl, stable_hash

from .loop import run_agent
from .prep import load_cfg, out_dir
from .prompts import CLOSED_BOOK, TEMPLATES, WITH_DOCS, extract_answer, format_docs

ALL_CONDS = ["C0", "C0S", "C1", "C2", "C3"]


def _score(pred, it):
    return int(exact_match(pred, it["gold"], it["aliases"])), int(contains_gold(pred, it["gold"], it["aliases"]))


def _docs_have_answer(docs, it):
    return int(any(contains_gold(d.get("title", "") + " " + d.get("text", ""), it["gold"], it["aliases"]) for d in docs))


def _todo(path, jobs):
    done = {r["key"] for r in read_jsonl(path)}
    return [j for j in jobs if j["key"] not in done]


def _chunks(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i: i + n]


def jobs_for(cond, model, items, variants, template="-", n_samples=1):
    jobs = []
    vs = {"C0S": ["BASE"], "C3": [v for v in variants if v != "BASE"]}.get(cond, variants)
    for it in items:
        for v in vs:
            for s in range(n_samples if cond == "C0S" else 1):
                key = stable_hash(model, template, cond, it["item_id"], v, s)
                jobs.append({"key": key, "item": it, "variant": v, "sample": s})
    return jobs


def run_condition(cond, llm, retriever, model, items, cfg, out, template="-"):
    g, r = cfg["generation"], cfg["retrieval"]
    path = out / (f"{cond}_{template}.jsonl" if cond == "C1" else f"{cond}.jsonl")
    jobs = jobs_for(cond, model, items, cfg["variants"], template, g["c0_samples"])
    if cond == "C0S":  # one job per item; the sampler returns all n samples at once
        jobs = [j for j in jobs if j["sample"] == 0]
    todo = _todo(path, jobs)
    print(f"[{model}/{cond}{'/' + template if cond == 'C1' else ''}] {len(todo)} to run ({len(jobs) - len(todo)} done)",
          flush=True)
    t0 = time.time()
    for chunk in _chunks(todo, g["chunk_size"]):
        recs = []
        base = {"model": model, "template": template, "cond": cond}
        if cond in ("C0", "C0S"):
            prompts = [llm.chat_prefix(CLOSED_BOOK.format(question=j["item"][j["variant"]])) for j in chunk]
            if cond == "C0":
                outs = llm.generate(prompts, g["c0_max_tokens"], stop=["\n"], temperature=0.0, logprobs=True)
            else:
                outs = llm.generate(prompts, g["c0_max_tokens"], stop=["\n"], temperature=g["sample_temperature"],
                                    n=g["c0_samples"], seed=cfg.get("seed", 0))
            for j, o in zip(chunk, outs):
                it = j["item"]
                if cond == "C0":
                    pred = extract_answer(o[0]["text"])
                    em, cont = _score(pred, it)
                    recs.append({**base, "key": j["key"], "item_id": it["item_id"], "variant": j["variant"],
                                 "pred": pred, "em": em, "contains": cont, "conf": o[0]["mean_logprob"],
                                 "finish": o[0]["finish_reason"], "raw": o[0]["text"][:300]})
                else:
                    preds = [extract_answer(s["text"]) for s in o]
                    ems = [_score(p, it)[0] for p in preds]
                    recs.append({**base, "key": j["key"], "item_id": it["item_id"], "variant": "BASE",
                                 "preds": preds, "n_correct": int(sum(ems)), "n": len(ems)})
        elif cond in ("C2", "C3"):
            queries = [j["item"]["BASE" if cond == "C3" else j["variant"]] for j in chunk]
            docs = retriever.search_batch(queries, r["top_k"])
            prompts = [llm.chat_prefix(WITH_DOCS.format(docs=format_docs(d, r["doc_max_words"]),
                                                        question=j["item"][j["variant"]]))
                       for j, d in zip(chunk, docs)]
            outs = llm.generate(prompts, g["c0_max_tokens"], stop=["\n"], temperature=0.0)
            for j, q, d, o in zip(chunk, queries, docs, outs):
                it = j["item"]
                pred = extract_answer(o[0]["text"])
                em, cont = _score(pred, it)
                recs.append({**base, "key": j["key"], "item_id": it["item_id"], "variant": j["variant"],
                             "pred": pred, "em": em, "contains": cont, "query": q[:500],
                             "docids": [x["docid"] for x in d], "ans_in_docs": _docs_have_answer(d, it),
                             "finish": o[0]["finish_reason"]})
        elif cond == "C1":
            msgs = [TEMPLATES[template].format(question=j["item"][j["variant"]]) for j in chunk]
            eps = run_agent(llm, retriever, msgs, max_searches=r["max_searches"], top_k=r["top_k"],
                            max_tokens=g["agent_max_tokens_per_turn"], final_tokens=g["final_answer_max_tokens"],
                            doc_max_words=r["doc_max_words"])
            for j, e in zip(chunk, eps):
                it = j["item"]
                em, cont = _score(e["pred"] or "", it)
                per_search = [_docs_have_answer(d, it) for d in e["docs"]]
                recs.append({**base, "key": j["key"], "item_id": it["item_id"], "variant": j["variant"],
                             "pred": e["pred"], "em": em, "contains": cont, "n_search": e["n_search"],
                             "queries": e["queries"], "docids": [[x["docid"] for x in d] for d in e["docs"]],
                             "ans_in_docs": per_search, "any_ans_in_docs": int(any(per_search)),
                             "forced": int(e["forced"]), "force_reason": e["force_reason"],
                             "turn_ends": e["turn_ends"], "transcript": e["transcript"]})
        append_jsonl(path, recs)
    print(f"[{model}/{cond}] finished in {time.time() - t0:.0f}s", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--conds", default=",".join(ALL_CONDS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    cfg = load_cfg(a.config)
    out = out_dir(cfg)
    items = read_df(out / "items.jsonl").to_dict("records")
    if a.limit:
        items = items[: a.limit]
    mcfg = cfg["models"][a.model]
    run_out = out / "runs" / a.model
    if a.limit:
        run_out = out / "smoke" / a.model
    run_out.mkdir(parents=True, exist_ok=True)

    from .llm import VLLMModel
    from .retriever import HTTPRetriever

    conds = [c.strip() for c in a.conds.split(",") if c.strip()]
    retriever = None
    if any(c in conds for c in ("C1", "C2", "C3")):
        retriever = HTTPRetriever(cfg["retrieval"]["server_url"], cache_path=out / "retrieval_cache.jsonl")
        print("[retrieval]", retriever.health())
    llm = VLLMModel(mcfg["id"], **cfg["vllm"])
    for cond in conds:
        if cond == "C1":
            for t in mcfg["templates"]:
                run_condition(cond, llm, retriever, a.model, items, cfg, run_out, template=t)
        else:
            run_condition(cond, llm, retriever, a.model, items, cfg, run_out)


if __name__ == "__main__":
    main()
