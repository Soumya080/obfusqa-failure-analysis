"""CPU tests for the H1 pilot: python -m pytest -q tests/test_h1.py"""
import math
import random

import numpy as np
import pandas as pd

from h1 import analyze, run, signals, style
from src.score import normalize_answer


# ---------------------------------------------------------------- style variants
def test_spell_noise_keeps_names_and_numbers():
    q = "In which year did Marie Curie receive her second Nobel Prize in chemistry?"
    out, k = style.spell_noise(q, seed=3, rate=0.5, max_edits=4)
    assert k >= 1 and out != q
    for keep in ["Marie Curie", "Nobel Prize"]:
        assert keep in out
    assert style.spell_noise(q, seed=3, rate=0.5)[0] == style.spell_noise(q, seed=3, rate=0.5)[0]  # deterministic
    q2 = "Who won the 1998 FIFA World Cup final?"
    out2, _ = style.spell_noise(q2, seed=1)
    assert "1998" in out2 and "FIFA World Cup" in out2


def test_validate_rewrite():
    base = "Who wrote the novel Pride and Prejudice?"
    ok, _ = style.validate_rewrite(base, "hey who wrote pride and prejudice, the novel?", "Jane Austen", [])
    assert ok
    ok, why = style.validate_rewrite(base, "who wrote that famous romance novel?", "Jane Austen", [])
    assert not ok and why.startswith("missing")
    ok, why = style.validate_rewrite(base, "was Pride and Prejudice by Jane Austen?", "Jane Austen", [])
    assert not ok and why == "answer_leak"


# ---------------------------------------------------------------- signals
def test_entropy_and_ptrue_and_dispersion():
    uni = {f"t{i}": math.log(0.25) for i in range(4)}
    assert abs(signals.entropy_topk(uni) - math.log(4)) < 1e-9
    peaked = {"a": math.log(0.99)}
    assert signals.entropy_topk(peaked) < 0.06          # leftover 0.01 counted as one outcome
    assert abs(signals.p_true({" Yes": math.log(0.6), "No": math.log(0.2), "Maybe": math.log(0.2)}) - 0.75) < 1e-9
    assert math.isnan(signals.p_true({"Hmm": 0.0}))
    assert signals.dispersion(["Paris", "paris.", "Paris", "Lyon", "Paris"]) == 1 - 4 / 5
    assert signals.neg_mean_logprob([-0.1, -0.3]) == 0.2
    assert signals.answer_span(["Par", "is", "\n", "x"]) == 2


# ---------------------------------------------------------------- run plumbing with a fake model
class FakeDetailed:
    """Answers from a lookup; confidence controlled per prompt."""

    def __init__(self, answer_fn, conf_fn):
        self.answer_fn, self.conf_fn, self.calls = answer_fn, conf_fn, 0

    def chat_prefix(self, m):
        return "<u>" + m + "</u>"

    def generate_detailed(self, prompts, max_tokens, temperature=0.0, n=1, top_k=20, stop=None, seed=None):
        res = []
        for p in prompts:
            self.calls += 1
            samples = []
            for j in range(n):
                if "Is the proposed answer correct" in p:
                    py = 1 - self.conf_fn(p)
                    samples.append({"text": "Yes", "finish_reason": "length", "token_logprobs": [0.0], "tokens": ["Yes"],
                                    "tops": [{"Yes": math.log(max(py, 1e-6)), "No": math.log(max(1 - py, 1e-6))}]})
                    continue
                ans = self.answer_fn(p, j if temperature > 0 else 0)
                u = self.conf_fn(p)
                toks = ans.split() + ["\n"]
                samples.append({"text": ans, "finish_reason": "stop", "tokens": toks,
                                "token_logprobs": [-u] * len(toks),
                                "tops": [{"a": math.log(max(1 - u, 1e-6)), "b": math.log(max(u, 1e-6))}] * len(toks)})
            res.append(samples)
        return res


def _items(n=60, seed=0):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        rows.append({"item_id": f"i{i:03d}", "BASE": f"What is the capital of Country{i}?",
                     "NEI": f"What is the capital of the riddle land number {i}?",
                     "DI": f"Not City{i}B: what is the capital of Country{i}?",
                     "CO": f"After a long history lesson, what is the capital of Country{i}?",
                     "gold": f"City{i}", "aliases": [], "leak_NEI": 0, "leak_DI": 0, "leak_CO": 0,
                     "_breaks": {v: rng.random() < 0.5 for v in ["NEI", "DI", "CO"]}})
    return rows


def _style(items):
    return pd.DataFrame([{"item_id": it["item_id"], "SPELL": it["BASE"].replace("capital", "captial"), "spell_valid": 1,
                          "CASUAL": "so whats the capital of " + it["BASE"].split(" of ")[1], "casual_valid": 1}
                         for it in items])


def _which(items, p):
    body = p.split("Question: ")[-1].split("</u>")[0].split("\nProposed")[0]
    for it in items:
        for v in ["BASE", "NEI", "DI", "CO"]:
            if it[v] == body:
                return it, v
        if body.startswith("so whats the capital of ") and body.endswith(it["BASE"].split(" of ")[1]):
            return it, "CASUAL"
        if body == it["BASE"].replace("capital", "captial"):
            return it, "SPELL"
    raise KeyError(body)


def _fake(items, planted=True):
    def answer(p, j):
        it, v = _which(items, p)
        broken = v in ("NEI", "DI", "CO") and it["_breaks"][v]
        return "Wrong" if broken else it["gold"]

    def conf(p):
        it, v = _which(items, p)
        broken = v in ("NEI", "DI", "CO") and it["_breaks"][v]
        rnd = (hash((it["item_id"], v)) % 100) / 1000
        if v in ("SPELL", "CASUAL"):
            return 0.45 + rnd                       # unusual wording -> uncertain, but still right
        if planted:
            return 0.05 + rnd                       # obfuscation failures are confident (blind)
        return (0.6 if broken else 0.05) + rnd      # detection works
    return FakeDetailed(answer, conf)


def _cfg(tmp):
    return {"obf_variants": ["NEI", "DI", "CO"], "style_variants": ["SPELL", "CASUAL"], "seed": 0,
            "generation": {"max_tokens": 16, "top_logprobs": 2, "n_samples": 3, "sample_temperature": 0.7,
                           "chunk_size": 50},
            "analysis": {"n_boot": 300, "seed": 0,
                         "h1": {"max_style_access_fail": 0.10, "max_obf_auroc": 0.65, "min_signals": 3,
                                "falsify_obf_auroc": 0.75, "silent_share": 0.5}}}


def _run_all(tmp, planted):
    items = _items()
    cfg = _cfg(tmp)
    df = pd.DataFrame([{k: v for k, v in it.items() if k != "_breaks"} for it in items])
    units = run.build_units(df, _style(items), cfg)
    llm = _fake(items, planted)
    d = tmp / ("p" if planted else "n")
    d.mkdir()
    run.run_greedy(llm, units, "fake", cfg, d / "greedy.jsonl")
    run.run_samples(llm, units, "fake", cfg, d / "samples.jsonl")
    run.run_ptrue(llm, units, "fake", cfg, d / "ptrue.jsonl", d / "greedy.jsonl")
    calls = llm.calls
    run.run_greedy(llm, units, "fake", cfg, d / "greedy.jsonl")      # resume: nothing new
    assert llm.calls == calls
    f = analyze.prepare(analyze.load_model_frame(d), df)
    rows = analyze.ignorance_rows(f, 300, 0)
    for vs in [["SPELL"], ["CASUAL"], ["NEI"], ["DI"], ["CO"], ["SPELL", "CASUAL"]]:
        rows += analyze.variant_rows(f, vs, "K", 300, 0)
    tab = pd.DataFrame(rows)
    return f, tab, analyze.model_verdict(tab, cfg["analysis"])


def test_units_and_records(tmp_path):
    f, tab, _ = _run_all(tmp_path, planted=True)
    assert set(f["variant"]) == {"BASE", "SPELL", "CASUAL", "NEI", "DI", "CO"}
    assert (f[f.variant == "BASE"]["em"] == 1).all()
    assert (f[f.variant.isin(["SPELL", "CASUAL"])]["em"] == 1).all()
    assert f[["neg_mean_logprob", "max_entropy", "one_minus_ptrue", "dispersion"]].notna().all().all()


def test_planted_blindness_is_supported(tmp_path):
    _, tab, v = _run_all(tmp_path, planted=True)
    sty = tab[(tab.variant == "SPELL+CASUAL") & (tab.signal == "composite")].iloc[0]
    assert sty["access_fail"] == 0 and sty["du_lo"] > 0
    nei = tab[(tab.variant == "NEI") & (tab.signal == "composite")].iloc[0]
    assert nei["auroc"] < 0.65
    assert v["call"] == "SUPPORTED" and v["style_control_ok"]


def test_planted_detection_is_falsified(tmp_path):
    _, tab, v = _run_all(tmp_path, planted=False)
    nei = tab[(tab.variant == "NEI") & (tab.signal == "composite")].iloc[0]
    assert nei["auroc"] > 0.9
    assert v["call"] == "FALSIFIED"
