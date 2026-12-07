"""Run one model through the H1 pilot. One model per process (frees the GPU on exit).

    python -m h1.run --model llama
    python -m h1.run --model qwen --limit 5     # smoke test -> <output_dir>/smoke/

For every (item, variant) with variant in BASE, SPELL, CASUAL, NEI, DI, CO:
    greedy   closed-book answer, with per-token log-probs and top-k   -> correctness, neg_mean_logprob, max_entropy
    samples  n answers at T = 0.7                                       -> dispersion, majority-correct (for K_major)
    ptrue    "is this answer correct?" on the greedy answer             -> one_minus_ptrue
Records: <output_dir>/runs/<model>/{greedy,samples,ptrue}.jsonl. Resumable by key.
"""
import argparse
import time

import pandas as pd

from agent.prompts import CLOSED_BOOK, extract_answer
from src.score import contains_gold, exact_match
from src.utils import append_jsonl, read_df, read_jsonl, stable_hash

from .common import load_cfg, out_dir
from .signals import PTRUE_PROMPT, answer_span, dispersion, max_entropy, neg_mean_logprob, p_true

ALL_VARIANTS = ["BASE", "SPELL", "CASUAL", "NEI", "DI", "CO"]


def build_units(items, style, cfg):
    """One unit per (item, variant) that has valid text."""
    st = style.set_index("item_id") if style is not None and len(style) else None
    units = []
    for it in items.to_dict("records"):
        for v in ["BASE"] + cfg["obf_variants"]:
            units.append({"item": it, "variant": v, "text": it[v]})
        if st is not None and it["item_id"] in st.index:
            s = st.loc[it["item_id"]]
            if "SPELL" in cfg["style_variants"] and int(s["spell_valid"]):
                units.append({"item": it, "variant": "SPELL", "text": s["SPELL"]})
            if "CASUAL" in cfg["style_variants"] and int(s["casual_valid"]):
                units.append({"item": it, "variant": "CASUAL", "text": s["CASUAL"]})
    return units


def _score(pred, it):
    return int(exact_match(pred, it["gold"], it["aliases"])), int(contains_gold(pred, it["gold"], it["aliases"]))


def _todo(path, units, stage, model):
    done = {r["key"] for r in read_jsonl(path)}
    out = []
    for u in units:
        u = dict(u, key=stable_hash("h1", model, stage, u["item"]["item_id"], u["variant"], u["text"]))
        if u["key"] not in done:
            out.append(u)
    return out


def _chunks(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i: i + n]


def run_greedy(llm, units, model, cfg, path):
    g = cfg["generation"]
    todo = _todo(path, units, "greedy", model)
    print(f"[{model}/greedy] {len(todo)} to run", flush=True)
    for chunk in _chunks(todo, g["chunk_size"]):
        prompts = [llm.chat_prefix(CLOSED_BOOK.format(question=u["text"])) for u in chunk]
        outs = llm.generate_detailed(prompts, g["max_tokens"], temperature=0.0, n=1, top_k=g["top_logprobs"],
                                     stop=["\n"])
        recs = []
        for u, o in zip(chunk, outs):
            o = o[0]
            k = answer_span(o.get("tokens", [""] * len(o["token_logprobs"])))
            pred = extract_answer(o["text"])
            em, cont = _score(pred, u["item"])
            recs.append({"key": u["key"], "model": model, "item_id": u["item"]["item_id"], "variant": u["variant"],
                         "pred": pred, "em": em, "contains": cont, "n_tokens": k,
                         "neg_mean_logprob": neg_mean_logprob(o["token_logprobs"][:k]),
                         "max_entropy": max_entropy(o["tops"][:k]), "finish": o["finish_reason"]})
        append_jsonl(path, recs)


def run_samples(llm, units, model, cfg, path):
    g = cfg["generation"]
    todo = _todo(path, units, "samples", model)
    print(f"[{model}/samples] {len(todo)} to run", flush=True)
    for chunk in _chunks(todo, g["chunk_size"]):
        prompts = [llm.chat_prefix(CLOSED_BOOK.format(question=u["text"])) for u in chunk]
        outs = llm.generate_detailed(prompts, g["max_tokens"], temperature=g["sample_temperature"],
                                     n=g["n_samples"], top_k=1, stop=["\n"], seed=cfg.get("seed", 0))
        recs = []
        for u, o in zip(chunk, outs):
            preds = [extract_answer(s["text"]) for s in o]
            ems = [_score(p, u["item"])[0] for p in preds]
            recs.append({"key": u["key"], "model": model, "item_id": u["item"]["item_id"], "variant": u["variant"],
                         "preds": preds, "n_correct": int(sum(ems)), "n": len(ems), "dispersion": dispersion(preds)})
        append_jsonl(path, recs)


def run_ptrue(llm, units, model, cfg, path, greedy_path):
    g = cfg["generation"]
    greedy = {(r["item_id"], r["variant"]): r["pred"] for r in read_jsonl(greedy_path)}
    units = [dict(u, pred=greedy.get((u["item"]["item_id"], u["variant"]), "")) for u in units]
    todo = _todo(path, units, "ptrue", model)
    print(f"[{model}/ptrue] {len(todo)} to run", flush=True)
    for chunk in _chunks(todo, g["chunk_size"]):
        prompts = [llm.chat_prefix(PTRUE_PROMPT.format(q=u["text"], a=u["pred"] or "(no answer)")) for u in chunk]
        outs = llm.generate_detailed(prompts, 1, temperature=0.0, n=1, top_k=g["top_logprobs"])
        recs = []
        for u, o in zip(chunk, outs):
            tops = o[0]["tops"]
            pt = p_true(tops[0]) if tops else float("nan")
            recs.append({"key": u["key"], "model": model, "item_id": u["item"]["item_id"], "variant": u["variant"],
                         "p_true": pt, "one_minus_ptrue": (1 - pt) if pt == pt else float("nan")})
        append_jsonl(path, recs)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--stages", default="greedy,samples,ptrue")
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    cfg = load_cfg(a.config)
    out = out_dir(cfg)
    items = read_df(cfg["items"])
    style_path = out / "style_variants.jsonl"
    if a.limit and (out / "smoke" / "style_variants.jsonl").exists():
        style_path = out / "smoke" / "style_variants.jsonl"
    style = read_df(style_path) if style_path.exists() else None
    if style is None:
        print("[h1] WARNING: no style_variants.jsonl; run `python -m h1.make_style` first (style arm missing)")
    lim = a.limit or cfg.get("item_limit")
    if lim:
        items = items.head(lim)
    units = build_units(items, style, cfg)
    run_dir = out / ("smoke" if a.limit else "runs") / a.model
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"[h1] {len(items)} items, {len(units)} (item, variant) units "
          f"({pd.Series([u['variant'] for u in units]).value_counts().to_dict()})")

    from agent.llm import VLLMModel

    from .signals import DetailedVLLM

    llm = DetailedVLLM(VLLMModel(cfg["models"][a.model]["id"], **cfg["vllm"]))
    t0 = time.time()
    stages = a.stages.split(",")
    if "greedy" in stages:
        run_greedy(llm, units, a.model, cfg, run_dir / "greedy.jsonl")
    if "samples" in stages:
        run_samples(llm, units, a.model, cfg, run_dir / "samples.jsonl")
    if "ptrue" in stages:
        run_ptrue(llm, units, a.model, cfg, run_dir / "ptrue.jsonl", run_dir / "greedy.jsonl")
    print(f"[h1/{a.model}] done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
