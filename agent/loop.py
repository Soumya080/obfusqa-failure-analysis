"""The adaptive-retrieval agent loop (condition C1), batched across episodes.

Protocol (Search-R1 style, same for every model):
  model writes ... <search> q </search>     -> we append <information> top-k docs </information>
  model writes ... <answer> a </answer>     -> episode done
  anything else (length cut, no tag)        -> forced answer
Budget: at most `max_searches` searches. A search request beyond the budget gets a forced answer.

Forced answer = append "<answer>" and let the model complete it (stop at </answer>). Forced episodes are
flagged, so the analysis can check they don't drive the result.
"""
from .prompts import STOP_AGENT, extract_answer, extract_search, format_docs, turn_end


def run_agent(llm, retriever, user_msgs, max_searches=4, top_k=3, max_tokens=512, final_tokens=48,
              doc_max_words=120):
    eps = [{"prefix": llm.chat_prefix(m), "transcript": "", "queries": [], "docs": [], "n_search": 0,
            "forced": False, "force_reason": None, "done": False, "pred": None, "turn_ends": []}
           for m in user_msgs]

    for _turn in range(max_searches + 1):
        active = [e for e in eps if not e["done"] and e["force_reason"] is None]
        if not active:
            break
        outs = llm.generate([e["prefix"] + e["transcript"] for e in active], max_tokens=max_tokens,
                            stop=STOP_AGENT, temperature=0.0)
        searching = []
        for e, o in zip(active, outs):
            o = o[0]
            text = o["text"]
            e["transcript"] += text
            e["_last"] = text
            end = turn_end(text)
            if o["finish_reason"] == "context_overflow":
                end = "overflow"
            e["turn_ends"].append(end)
            if end == "answer":
                e["done"] = True
                e["pred"] = extract_answer(text)
            elif end == "search" and e["n_search"] < max_searches:
                searching.append(e)
            elif end == "search":
                e["force_reason"] = "budget"
            else:
                e["force_reason"] = end   # 'other' (no tag / length) or 'overflow'
        if searching:
            qs = [extract_search(e["_last"]) for e in searching]
            results = retriever.search_batch(qs, top_k)
            for e, q, docs in zip(searching, qs, results):
                e["n_search"] += 1
                e["queries"].append(q)
                e["docs"].append(docs)
                e["transcript"] += f"\n\n<information>{format_docs(docs, doc_max_words)}</information>\n\n"

    # Episodes still open: they used their last turn to search, ran out of budget, or never tagged.
    pending = [e for e in eps if not e["done"]]
    for e in pending:
        if e["force_reason"] is None:
            e["force_reason"] = "turns"
    if pending:
        prompts = []
        for e in pending:
            sep = "" if e["transcript"].endswith("\n") or not e["transcript"] else "\n"
            e["transcript"] += sep + "<answer>"
            prompts.append(e["prefix"] + e["transcript"])
        outs = llm.generate(prompts, max_tokens=final_tokens, stop=["</answer>"], temperature=0.0)
        for e, o in zip(pending, outs):
            text = o[0]["text"]
            e["transcript"] += text
            e["pred"] = extract_answer("<answer>" + text if "</answer>" in text else "<answer>" + text + "</answer>")
            e["forced"] = True
            e["done"] = True
    for e in eps:
        e.pop("_last", None)
    return eps
