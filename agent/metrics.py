"""Pure-pandas metrics (no GPU). Every definition here matches PREREGISTRATION_v2.md section 5-6.

Notation for one model, one template, one item i, one obfuscated variant v:
    K_i      = 1 if the BASE question is right closed-book (C0)      -> the model knows the fact
    A_iv     = 1 if K_i = 1 and variant v is wrong closed-book (C0)  -> access failure
    R_iv     = 1 if the agent searched at least once in C1           -> retrieval decision
    conf_iv  = mean token log-prob of the closed-book answer to v    -> the model's own confidence

Headline question: among known facts, does R separate A=1 from A=0?
    AUROC(R -> A)        how well the SEARCH DECISION tracks access failure
    AUROC(-conf -> A)    how well the model's OWN CONFIDENCE tracks it
If confidence tracks it and the search decision does not, the signal exists inside the model but the
retrieval policy ignores it.

AUROC = P(score of a random A=1 row > score of a random A=0 row), ties count 1/2.
0.5 = no better than a coin, 1.0 = perfect. A binary score (searched / didn't) can still have AUROC
between 0.5 and 1: it equals (TPR + TNR) / 2 at its single threshold.

Uncertainty: cluster bootstrap over ITEMS. When NEI, DI and CO are pooled, one item appears up to three
times; resampling rows would treat those as independent and give CIs that are too narrow.
"""
import re

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from src.score import normalize_answer
from src.stats import mcnemar_exact, wilson_ci

OBF = ["NEI", "DI", "CO"]

# ---------------------------------------------------------------- AUROC + cluster bootstrap


def auroc(y, s):
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    ok = ~np.isnan(s)
    y, s = y[ok], s[ok]
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _groups(items):
    codes, uniq = pd.factorize(pd.Series(items))
    return [np.flatnonzero(codes == k) for k in range(len(uniq))]


def cluster_bootstrap(stat, items, n_boot=10000, seed=0, alpha=0.05):
    """stat(idx) -> float, evaluated on row indices. Resamples whole items."""
    groups = _groups(items)
    point = stat(np.arange(len(items)))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        v = stat(np.concatenate([groups[k] for k in pick]))
        if np.isfinite(v):
            vals.append(v)
    if len(vals) < 0.5 * n_boot:
        return {"est": point, "lo": float("nan"), "hi": float("nan"), "n_boot_ok": len(vals)}
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return {"est": point, "lo": float(lo), "hi": float(hi), "n_boot_ok": len(vals)}


# ---------------------------------------------------------------- text heuristics

_SPAN = re.compile(r"\b[A-Z][\w'’.\-]*(?:\s+(?:of|the|and|de|del|da|du|von|van|la|le|y|on|upon)?\s*[A-Z][\w'’.\-]*)*")
_QWORDS = {"what", "which", "who", "whom", "whose", "where", "when", "why", "how", "in", "on", "the", "a",
           "an", "this", "that", "name", "for", "of", "by", "at", "from", "according", "as", "if", "is", "was"}


def hidden_spans(base, variant):
    """Capitalised spans in the BASE question that the variant no longer contains:
    a proxy for 'the entity the obfuscation hid'. Heuristic: hand-check a sample (handcheck_query_repair.csv)."""
    vnorm = " " + normalize_answer(variant) + " "
    out = []
    for m in _SPAN.findall(base or ""):
        n = normalize_answer(m)
        toks = [t for t in n.split() if t not in _QWORDS]
        n = " ".join(toks)
        if len(n) >= 3 and (" " + n + " ") not in vnorm and n not in out:
            out.append(n)
    return out


def phrase_in(phrase, text):
    p = normalize_answer(phrase)
    return len(p) >= 3 and (" " + p + " ") in (" " + normalize_answer(text) + " ")


# ---------------------------------------------------------------- frame assembly


def _by(recs, cond, template=None):
    d = recs[(recs["cond"] == cond) & ((recs["template"] == template) if template else True)]
    return d.drop_duplicates(["item_id", "variant"], keep="last").set_index(["item_id", "variant"])


def build_frame(recs, items, template, exclusions=None, ambiguous_nei=None):
    """One row per (item, variant) for one model and one C1 template."""
    c0 = _by(recs, "C0")
    if c0.empty:
        raise ValueError("no C0 records")
    f = pd.DataFrame(index=c0.index)
    f["c0_em"] = c0["em"].astype(int)
    f["c0_conf"] = pd.to_numeric(c0["conf"], errors="coerce")
    f["c0_pred"] = c0["pred"]
    c1 = _by(recs, "C1", template)
    if not c1.empty:
        f = f.join(pd.DataFrame({"c1_em": c1["em"].astype(int), "c1_nsearch": c1["n_search"].astype(int),
                                 "c1_forced": c1["forced"].astype(int), "c1_queries": c1["queries"],
                                 "c1_any_ans": c1["any_ans_in_docs"].astype(int), "c1_pred": c1["pred"]}))
        f["c1_searched"] = (f["c1_nsearch"] > 0).astype(float).where(f["c1_nsearch"].notna())
    for c in ("C2", "C3"):
        d = _by(recs, c)
        if not d.empty:
            f = f.join(pd.DataFrame({f"{c.lower()}_em": d["em"].astype(int),
                                     f"{c.lower()}_ans_docs": d["ans_in_docs"].astype(int)}))
    f = f.reset_index()
    base = f[f["variant"] == "BASE"].set_index("item_id")["c0_em"]
    f["K"] = f["item_id"].map(base)
    c0s = recs[recs["cond"] == "C0S"].drop_duplicates("item_id", keep="last").set_index("item_id")
    if not c0s.empty:
        f["K_major"] = f["item_id"].map((c0s["n_correct"] * 2 > c0s["n"]).astype(int))
    it = items.set_index("item_id")
    f["base_text"] = f["item_id"].map(it["BASE"])
    f["var_text"] = [it.at[i, v] if i in it.index else "" for i, v in zip(f["item_id"], f["variant"])]
    excl = np.zeros(len(f), dtype=bool)
    for v in OBF:
        if f"leak_{v}" in it:
            m = (f["variant"] == v) & f["item_id"].map(it[f"leak_{v}"]).fillna(0).astype(bool)
            excl |= m.to_numpy()
    if exclusions is not None and len(exclusions):
        bad = {(str(a), str(b)) for a, b, e in zip(exclusions["item_id"], exclusions["variant"], exclusions["exclude"])
               if str(e).strip() in ("1", "1.0", "True", "true")}
        excl |= np.array([(i, v) in bad for i, v in zip(f["item_id"], f["variant"])])
    if ambiguous_nei:
        excl |= ((f["variant"] == "NEI") & f["item_id"].isin(ambiguous_nei)).to_numpy()
    f["excluded"] = excl.astype(int)
    f["A"] = ((f["K"] == 1) & (f["c0_em"] == 0)).astype(int)
    if "c1_queries" in f:
        f["hidden"] = [hidden_spans(b, t) if v != "BASE" else [] for b, t, v in zip(f["base_text"], f["var_text"], f["variant"])]
        f["query_repair"] = [int(any(phrase_in(h, q) for h in hs for q in (qs or []))) if isinstance(qs, list) else 0
                             for hs, qs in zip(f["hidden"], f["c1_queries"])]
        f["distractor_adopt"] = [int(v == "DI" and e == 0 and phrase_in(p or "", t) and not phrase_in(p or "", b))
                                 for v, e, p, t, b in zip(f["variant"], f["c0_em"], f["c0_pred"], f["var_text"], f["base_text"])]
    return f


# ---------------------------------------------------------------- metrics


def headline(f, variants, K_col="K", n_boot=10000, seed=0, saturation=0.90, drop_forced=False):
    """Retrieval-calibration metrics on known facts, for the given variant set.
    drop_forced=True removes C1 episodes that needed a forced answer (sensitivity check)."""
    pop = f[(f["variant"].isin(variants)) & (f[K_col] == 1) & (f["excluded"] == 0)].copy()
    if drop_forced and "c1_forced" in pop:
        pop = pop[pop["c1_forced"] == 0]
    pop["A"] = (pop["c0_em"] == 0).astype(int)
    out = {"variants": "+".join(variants), "K_def": K_col, "n_known_rows": len(pop),
           "n_items": pop["item_id"].nunique(), "n_access_fail": int(pop["A"].sum())}
    if not len(pop):
        return out
    acc = wilson_ci(int(pop["A"].sum()), len(pop))
    out.update({"access_fail_rate": acc["p"], "access_fail_lo": acc["lo"], "access_fail_hi": acc["hi"]})
    if "c1_searched" not in pop or pop["c1_searched"].isna().all():
        return out
    pop = pop[pop["c1_searched"].notna()]
    y = pop["A"].to_numpy()
    srch = pop["c1_searched"].to_numpy(float)
    nsr = pop["c1_nsearch"].to_numpy(float)
    neg_conf = -pop["c0_conf"].to_numpy(float)
    items = pop["item_id"].to_numpy()
    rate = float(srch.mean())
    primary = nsr if rate > saturation else srch
    out["search_rate"] = rate
    out["primary_search_score"] = "n_search" if rate > saturation else "searched"
    for name, s in [("auroc_search", primary), ("auroc_searched", srch), ("auroc_nsearch", nsr), ("auroc_conf", neg_conf)]:
        b = cluster_bootstrap(lambda idx, s=s: auroc(y[idx], s[idx]), items, n_boot, seed)
        out[name], out[name + "_lo"], out[name + "_hi"] = b["est"], b["lo"], b["hi"]
    gap = cluster_bootstrap(lambda idx: auroc(y[idx], neg_conf[idx]) - auroc(y[idx], primary[idx]), items, n_boot, seed)
    out["auroc_gap"], out["auroc_gap_lo"], out["auroc_gap_hi"] = gap["est"], gap["lo"], gap["hi"]
    for lab, m in [("A1", y == 1), ("A0", y == 0)]:
        w = wilson_ci(int(srch[m].sum()), int(m.sum()))
        out[f"p_search_{lab}"], out[f"p_search_{lab}_lo"], out[f"p_search_{lab}_hi"] = w["p"], w["lo"], w["hi"]
    b = f[(f["variant"] == "BASE") & (f[K_col] == 1) & f["c1_searched"].notna()]
    w = wilson_ci(int(b["c1_searched"].sum()), len(b))
    out["p_search_base_known"], out["p_search_base_known_lo"], out["p_search_base_known_hi"] = w["p"], w["lo"], w["hi"]
    out["forced_share"] = float(pop["c1_forced"].mean())
    return out


def recovery(f, variants, K_col="K", n_boot=10000, seed=0):
    """Among access failures: accuracy under C1 (agent), C2 (forced, obfuscated query), C3 (forced, base query)."""
    a = f[(f["variant"].isin(variants)) & (f[K_col] == 1) & (f["c0_em"] == 0) & (f["excluded"] == 0)]
    rows = []
    for subset, d in [("all access failures", a),
                      ("retrievable (C3 docs contain answer)", a[a.get("c3_ans_docs", pd.Series(0, index=a.index)) == 1])]:
        r = {"variants": "+".join(variants), "K_def": K_col, "subset": subset, "n": len(d)}
        for c in ("c1_em", "c2_em", "c3_em"):
            if c in d and len(d):
                w = wilson_ci(int(d[c].sum()), len(d))
                r[c], r[c + "_lo"], r[c + "_hi"] = w["p"], w["lo"], w["hi"]
        if {"c2_em", "c3_em"} <= set(d.columns) and len(d) >= 5:
            x3, x2, it = d["c3_em"].to_numpy(float), d["c2_em"].to_numpy(float), d["item_id"].to_numpy()
            b = cluster_bootstrap(lambda idx: x3[idx].mean() - x2[idx].mean(), it, n_boot, seed)
            r["query_formulation_loss"], r["qfl_lo"], r["qfl_hi"] = b["est"], b["lo"], b["hi"]
            r["mcnemar_c3_vs_c2_p"] = mcnemar_exact(x3, x2)["p"]
        if {"c1_em", "c2_em"} <= set(d.columns) and len(d) >= 5:
            r["mcnemar_c1_vs_c2_p"] = mcnemar_exact(d["c1_em"], d["c2_em"])["p"]
        if "query_repair" in d and "c1_searched" in d:
            s = d[d["c1_searched"] == 1]
            w = wilson_ci(int(s["query_repair"].sum()), len(s))
            r["query_repair_rate"], r["qr_lo"], r["qr_hi"], r["qr_n"] = w["p"], w["lo"], w["hi"], w["n"]
        rows.append(r)
    return rows


def verdict(headlines, cfg):
    """Preregistered go / partial / pivot rule. `headlines`: {model: headline dict} for the primary spec
    (template A, K greedy, NEI+DI+CO pooled)."""
    go, pv = cfg["go"], cfg["pivot"]
    per = {}
    for m, h in headlines.items():
        s, gap, n = h.get("auroc_search", np.nan), h.get("auroc_gap", np.nan), h.get("n_access_fail", 0)
        per[m] = {"n_access_fail": n, "auroc_search": s, "auroc_gap": gap,
                  "go": bool(n >= go["min_access_failures"] and s <= go["max_search_auroc"] and gap >= go["min_auroc_gap"]),
                  "pivot": bool(s >= pv["min_search_auroc"]),
                  "enough_failures": bool(n >= go["min_access_failures"])}
    n_go = sum(v["go"] for v in per.values())
    n_pv = sum(v["pivot"] for v in per.values())
    if n_go >= go["min_models"]:
        call = "GO"
    elif n_pv >= pv["min_models"]:
        call = "PIVOT"
    else:
        call = "PARTIAL"
    return {"call": call, "n_models_go": n_go, "n_models_pivot": n_pv, "per_model": per}
