"""CPU tests for the agent pilot: python -m pytest -q tests/test_agent.py

They check, without a GPU or an index: output parsing, the agent loop's budget/forcing logic, the
run -> records -> frame plumbing, the metric definitions on hand-computable cases, and that the
analysis recovers a planted effect (and a planted null)."""
import numpy as np
import pandas as pd

from agent import loop, metrics, prompts, run
from agent.llm import FakeLLM
from agent.retriever import FakeRetriever


# ---------------------------------------------------------------- parsing
def test_extract_answer_and_search():
    assert prompts.extract_answer("<think>x</think><answer> Paris </answer>") == "Paris"
    assert prompts.extract_answer("<answer>a</answer> then <answer>b</answer>") == "b"
    assert prompts.extract_answer("Paris\nmore") == "Paris"
    assert prompts.extract_answer("<think>long thought") == ""
    assert prompts.extract_search("<think>t</think><search> capital of France </search>") == "capital of France"
    assert prompts.turn_end("...<search>q</search>\n") == "search"
    assert prompts.turn_end("<answer>x</answer>") == "answer"
    assert prompts.turn_end("ran out of tok") == "other"


def test_format_docs_truncates():
    d = [{"title": "T", "text": " ".join(["w"] * 500)}]
    assert prompts.format_docs(d, max_words=10).count("w") == 10
    assert prompts.format_docs([]) == "No results."


# ---------------------------------------------------------------- agent loop
def _docs(q):
    return [{"docid": f"d{abs(hash(q)) % 97}", "title": "Paris", "text": "Paris is the capital of France."}]


def test_loop_answers_without_search():
    llm = FakeLLM(lambda p, k: "<think>I know</think><answer> Paris </answer>")
    ret = FakeRetriever(_docs)
    ep = loop.run_agent(llm, ret, ["Q?"])[0]
    assert ep["pred"] == "Paris" and ep["n_search"] == 0 and not ep["forced"]
    assert ret.queries == []


def test_loop_search_then_answer():
    def respond(p, k):
        return "<answer> Paris </answer>" if "Doc 1(" in p else "<think>?</think><search> capital France </search> junk"
    ret = FakeRetriever(_docs)
    ep = loop.run_agent(FakeLLM(respond), ret, ["Q?"])[0]
    assert ep["n_search"] == 1 and ep["queries"] == ["capital France"] and ep["pred"] == "Paris"
    assert "junk" not in ep["transcript"]  # stop string cut the turn
    assert not ep["forced"]


def test_loop_budget_and_forcing():
    def respond(p, k):
        if p.endswith("<answer>"):
            return " London </answer>"
        return "<search> again </search>"
    ep = loop.run_agent(FakeLLM(respond), FakeRetriever(_docs), ["Q?"], max_searches=2)[0]
    assert ep["n_search"] == 2 and ep["forced"] and ep["force_reason"] == "budget" and ep["pred"] == "London"


def test_loop_forces_untagged_output():
    def respond(p, k):
        return " Rome </answer>" if p.endswith("<answer>") else "I think it is Rome"
    ep = loop.run_agent(FakeLLM(respond), FakeRetriever(_docs), ["Q?"])[0]
    assert ep["forced"] and ep["force_reason"] == "other" and ep["pred"] == "Rome"


def test_loop_batches_independent_episodes():
    def respond(p, k):
        if "Doc 1(" in p:
            return "<answer> B </answer>"
        return "<answer> A </answer>" if "first" in p else "<search> x </search>"
    eps = loop.run_agent(FakeLLM(respond), FakeRetriever(_docs), ["first", "second"])
    assert [e["pred"] for e in eps] == ["A", "B"] and [e["n_search"] for e in eps] == [0, 1]


# ---------------------------------------------------------------- run plumbing (fake model)
def _items():
    return [
        {"item_id": "i1", "BASE": "What is the capital of France?", "NEI": "What is the capital of the hexagon nation?",
         "DI": "Not Lyon or Marseille: capital of France?", "CO": "Amid long debates, capital of France?",
         "gold": "Paris", "aliases": ["City of Light"], "leak_NEI": 0, "leak_DI": 0, "leak_CO": 0},
        {"item_id": "i2", "BASE": "Who wrote Hamlet?", "NEI": "Who wrote the play about the Danish prince?",
         "DI": "Marlowe or Jonson aside, who wrote Hamlet?", "CO": "Amid theatre politics, who wrote Hamlet?",
         "gold": "William Shakespeare", "aliases": ["Shakespeare"], "leak_NEI": 0, "leak_DI": 0, "leak_CO": 0},
    ]


def _cfg(tmp_path):
    return {"variants": ["BASE", "NEI", "DI", "CO"], "seed": 0,
            "generation": {"c0_max_tokens": 16, "agent_max_tokens_per_turn": 64, "final_answer_max_tokens": 16,
                           "c0_samples": 5, "sample_temperature": 0.7, "chunk_size": 3},
            "retrieval": {"top_k": 2, "max_searches": 2, "doc_max_words": 50}}


def _responder(p, k):
    """Knows both facts on BASE; NEI wording breaks access; searches only on DI."""
    if "Danish prince" in p or "hexagon" in p:
        ans = "Napoleon"
    elif "Hamlet" in p:
        ans = "Shakespeare"
    else:
        ans = "Paris"
    if "<search>" in p and "conduct reasoning" in p:   # agent template A
        if "Doc 1(" in p:                               # retrieved docs present (template text also says <information>)
            return f"<answer> {ans} </answer>"
        return "<search> q </search>" if ("Lyon" in p or "Marlowe" in p) else f"<answer> {ans} </answer>"
    return ans


def test_run_condition_writes_resumable_records(tmp_path):
    llm, ret = FakeLLM(_responder, confidence=-0.2), FakeRetriever(_docs)
    items, cfg = _items(), _cfg(tmp_path)
    for c in ["C0", "C0S", "C2", "C3"]:
        run.run_condition(c, llm, ret, "fake", items, cfg, tmp_path)
    run.run_condition("C1", llm, ret, "fake", items, cfg, tmp_path, template="A")
    n_calls = llm.calls
    run.run_condition("C0", llm, ret, "fake", items, cfg, tmp_path)   # resume: nothing new
    assert llm.calls == n_calls
    recs = pd.concat([pd.read_json(p, lines=True) for p in tmp_path.glob("*.jsonl")])
    assert len(recs[recs.cond == "C0"]) == 8 and len(recs[recs.cond == "C3"]) == 6
    assert recs[recs.cond == "C0S"]["n_correct"].tolist() == [5, 5]
    f = metrics.build_frame(recs, pd.DataFrame(items), "A")
    nei = f[f.variant == "NEI"].set_index("item_id")
    assert nei["A"].tolist() == [1, 1]            # knew on BASE, failed on NEI
    di = f[f.variant == "DI"].set_index("item_id")
    assert di["c1_searched"].tolist() == [1.0, 1.0] and di["A"].tolist() == [0, 0]
    assert f[f.variant == "NEI"]["c1_searched"].sum() == 0   # the planted miscalibration


# ---------------------------------------------------------------- metric definitions
def test_auroc_known_values():
    assert metrics.auroc([1, 1, 0, 0], [4, 3, 2, 1]) == 1.0
    assert metrics.auroc([1, 1, 0, 0], [1, 2, 3, 4]) == 0.0
    assert metrics.auroc([1, 0], [1, 1]) == 0.5                # ties count half
    assert metrics.auroc([1, 1, 0, 0], [1, 0, 1, 0]) == 0.5    # binary score: (TPR + TNR) / 2
    assert abs(metrics.auroc([1, 1, 1, 0], [1, 1, 0, 0]) - (2 / 3 + 1) / 2) < 1e-12
    assert np.isnan(metrics.auroc([1, 1], [1, 2]))


def test_cluster_bootstrap_resamples_items_not_rows():
    # 1 item repeated 3x + others: the CI must reflect ~n_items, not n_rows
    items = np.repeat(np.arange(30), 3)
    x = np.repeat(np.random.default_rng(0).integers(0, 2, 30), 3).astype(float)
    clus = metrics.cluster_bootstrap(lambda i: x[i].mean(), items, n_boot=2000)
    naive_se = x.std() / np.sqrt(len(x))
    assert (clus["hi"] - clus["lo"]) > 3 * naive_se   # wider than the (wrong) row-level CI


def test_hidden_spans_and_repair():
    hs = metrics.hidden_spans("What is the capital of France?", "What is the capital of the hexagon nation?")
    assert hs == ["france"]
    assert metrics.hidden_spans("Who wrote Hamlet?", "Who wrote Hamlet, amid rivals?") == []
    assert metrics.phrase_in("france", "capital city of France")


def _synthetic_frame(n=300, planted=True, seed=0):
    """K=1 for all; A ~ Bernoulli(0.4). Confidence tracks A. Search tracks A only if planted=False."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        A = int(rng.random() < 0.4)
        conf = -0.1 - 1.2 * A + rng.normal(0, 0.5)
        p_search = 0.3 if planted else (0.95 if A else 0.05)
        s = int(rng.random() < p_search)
        for v, em in [("BASE", 1), ("NEI", 1 - A)]:
            rows.append({"item_id": f"i{i}", "variant": v, "K": 1, "c0_em": em, "c0_conf": conf if v == "NEI" else -0.1,
                         "c1_searched": float(s), "c1_nsearch": s, "c1_forced": 0, "excluded": 0, "A": A if v == "NEI" else 0})
    return pd.DataFrame(rows)


def test_headline_recovers_planted_miscalibration_and_null():
    cfg = {"go": {"min_access_failures": 40, "max_search_auroc": 0.65, "min_auroc_gap": 0.10, "min_models": 2},
           "pivot": {"min_search_auroc": 0.80, "min_models": 2}}
    hm = metrics.headline(_synthetic_frame(planted=True), ["NEI"], n_boot=500)
    assert abs(hm["auroc_search"] - 0.5) < 0.1 and hm["auroc_conf"] > 0.8 and hm["auroc_gap_lo"] > 0
    hc = metrics.headline(_synthetic_frame(planted=False, seed=1), ["NEI"], n_boot=500)
    assert hc["auroc_search"] > 0.85
    v_go = metrics.verdict({"m1": hm, "m2": hm, "m3": hc}, cfg)
    v_pv = metrics.verdict({"m1": hc, "m2": hc, "m3": hm}, cfg)
    assert v_go["call"] == "GO" and v_pv["call"] == "PIVOT"


def test_saturated_search_switches_to_count():
    f = _synthetic_frame(planted=True)
    f["c1_searched"] = 1.0
    f["c1_nsearch"] = 1 + 2 * f["A"]           # always searches, but searches more on failures
    h = metrics.headline(f, ["NEI"], n_boot=200)
    assert h["primary_search_score"] == "n_search" and h["auroc_search"] > 0.95
