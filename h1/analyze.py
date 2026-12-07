"""H1 analysis: tables, figure, preregistered verdict. CPU only.

    python -m h1.analyze [--smoke]

Definitions (PREREGISTRATION_H1.md):
  K_i            BASE greedy answer correct (robustness check: K_major = majority of 5 samples correct)
  A_iv           K_i = 1 and variant v answered wrong                     (access failure)
  z_s(i, v)      signal s standardised by its mean/SD over known BASE rows of that model
  composite      mean of the available z_s (equal weight; each signal is "higher = more uncertain")
  du_s(i, v)     z_s(i, v) - z_s(i, BASE)                                  (paired uncertainty change)
  AUROC_s(v)     how well signal s on variant v separates A=1 from A=0 among known facts
  silent share   among A=1 rows: composite(v) <= median composite of known BASE rows
                 i.e. the failure looks no more uncertain than a typical correct BASE answer
  ignorance AUROC  on BASE, all items: how well s separates wrong from right. The setting where
                 uncertainty is known to work (AdaRAGUE); the reference point for the variants.
"""
import argparse
import json

import numpy as np
import pandas as pd

from agent.analyze import load_hand
from agent.metrics import auroc, cluster_bootstrap
from src.stats import wilson_ci
from src.utils import read_df, read_jsonl

from .common import load_cfg, out_dir

SIGNALS = ["neg_mean_logprob", "max_entropy", "one_minus_ptrue", "dispersion"]
STYLE = ["SPELL", "CASUAL"]


def load_model_frame(run_dir):
    g = pd.DataFrame(read_jsonl(run_dir / "greedy.jsonl"))
    if g.empty:
        return g
    key = ["item_id", "variant"]
    f = g.drop_duplicates(key, keep="last")[key + ["pred", "em", "contains", "n_tokens", "neg_mean_logprob", "max_entropy"]]
    s = pd.DataFrame(read_jsonl(run_dir / "samples.jsonl"))
    if len(s):
        f = f.merge(s.drop_duplicates(key, keep="last")[key + ["dispersion", "n_correct", "n"]], on=key, how="left")
    p = pd.DataFrame(read_jsonl(run_dir / "ptrue.jsonl"))
    if len(p):
        f = f.merge(p.drop_duplicates(key, keep="last")[key + ["p_true", "one_minus_ptrue"]], on=key, how="left")
    for c in SIGNALS:
        if c not in f:
            f[c] = np.nan
    return f


def prepare(f, items, excl=None, ambiguous_nei=None):
    f = f.copy()
    base = f[f["variant"] == "BASE"].set_index("item_id")
    f["K"] = f["item_id"].map(base["em"]).fillna(0).astype(int)
    if "n_correct" in base:
        f["K_major"] = f["item_id"].map((base["n_correct"] * 2 > base["n"]).astype(int)).fillna(0).astype(int)
    it = items.set_index("item_id")
    ex = np.zeros(len(f), dtype=bool)
    for v in ["NEI", "DI", "CO"]:
        if f"leak_{v}" in it:
            ex |= ((f["variant"] == v) & f["item_id"].map(it[f"leak_{v}"]).fillna(0).astype(bool)).to_numpy()
    if excl is not None and len(excl):
        bad = {(str(a), str(b)) for a, b, e in zip(excl["item_id"], excl["variant"], excl["exclude"])
               if str(e).strip() in ("1", "1.0", "True", "true")}
        ex |= np.array([(i, v) in bad for i, v in zip(f["item_id"], f["variant"])])
    if ambiguous_nei:
        ex |= ((f["variant"] == "NEI") & f["item_id"].isin(ambiguous_nei)).to_numpy()
    f["excluded"] = ex.astype(int)
    # standardise each signal on known BASE rows
    kb = f[(f["variant"] == "BASE") & (f["K"] == 1)]
    zcols = []
    for s in SIGNALS:
        mu, sd = kb[s].mean(), kb[s].std()
        f["z_" + s] = (f[s] - mu) / sd if sd and sd == sd and sd > 0 else np.nan
        zcols.append("z_" + s)
    f["z_composite"] = f[zcols].mean(axis=1, skipna=True)
    f.attrs["degenerate_signals"] = [s for s in SIGNALS if f["z_" + s].isna().all()]
    bz = f[f["variant"] == "BASE"].set_index("item_id")
    for s in SIGNALS + ["composite"]:
        f["du_" + s] = f["z_" + s] - f["item_id"].map(bz["z_" + s])
    f["A"] = ((f["K"] == 1) & (f["em"] == 0) & (f["variant"] != "BASE")).astype(int)
    return f


def _nanmean(x):
    x = np.asarray(x, dtype=float)
    return float(np.mean(x[~np.isnan(x)])) if np.any(~np.isnan(x)) else float("nan")


def _boot(stat, items, n_boot, seed):
    b = cluster_bootstrap(stat, items, n_boot, seed)
    return b["est"], b["lo"], b["hi"]


def variant_rows(f, variants, K_col, n_boot, seed, label=None):
    """Metrics for known facts on one variant (or pooled variants)."""
    pop = f[f["variant"].isin(variants) & (f[K_col] == 1) & (f["excluded"] == 0)].copy()
    pop["A"] = (pop["em"] == 0).astype(int)
    name = label or "+".join(variants)
    out = []
    if not len(pop):
        return out
    acc = wilson_ci(int(pop["A"].sum()), len(pop))
    kb = f[(f["variant"] == "BASE") & (f[K_col] == 1)]
    thr = kb["z_composite"].median()
    items = pop["item_id"].to_numpy()
    y = pop["A"].to_numpy()
    for s in SIGNALS + ["composite"]:
        z = pop["z_" + s].to_numpy(float)
        du = pop["du_" + s].to_numpy(float)
        r = {"variant": name, "K_def": K_col, "signal": s, "n_known": len(pop), "n_items": pop["item_id"].nunique(),
             "n_access_fail": int(y.sum()), "access_fail": acc["p"], "access_fail_lo": acc["lo"],
             "access_fail_hi": acc["hi"]}
        r["du"], r["du_lo"], r["du_hi"] = _boot(lambda i: _nanmean(du[i]), items, n_boot, seed)
        if y.sum() and (1 - y).sum():
            r["du_A1"] = _nanmean(du[y == 1])
            r["du_A0"] = _nanmean(du[y == 0])
        r["auroc"], r["auroc_lo"], r["auroc_hi"] = _boot(lambda i: auroc(y[i], z[i]), items, n_boot, seed)
        if s == "composite" and y.sum():
            r["silent_share"] = float(np.mean(z[y == 1] <= thr))
        out.append(r)
    return out


def ignorance_rows(f, n_boot, seed):
    b = f[f["variant"] == "BASE"]
    y = (b["em"] == 0).astype(int).to_numpy()
    items = b["item_id"].to_numpy()
    rows = []
    for s in SIGNALS + ["composite"]:
        z = b["z_" + s].to_numpy(float)
        est, lo, hi = _boot(lambda i: auroc(y[i], z[i]), items, n_boot, seed)
        rows.append({"variant": "BASE (ignorance)", "K_def": "-", "signal": s, "n_known": len(b),
                     "n_access_fail": int(y.sum()), "auroc": est, "auroc_lo": lo, "auroc_hi": hi})
    return rows


def model_verdict(tab, cfg):
    h = cfg["h1"]
    get = lambda v, s: tab[(tab["variant"] == v) & (tab["signal"] == s)]  # noqa: E731
    style = get("+".join(STYLE), "composite")
    if not len(style):
        style = pd.concat([get(v, "composite") for v in STYLE])
    style_ok = bool(len(style)) and bool(((style["access_fail"] <= h["max_style_access_fail"]) & (style["du_lo"] > 0)).any())
    per = {}
    for v in ["NEI", "DI"]:
        rows = tab[(tab["variant"] == v) & (tab["signal"].isin(SIGNALS))]
        comp = get(v, "composite")
        n_a = int(comp["n_access_fail"].iloc[0]) if len(comp) else 0
        n_blind = int((rows["auroc"] <= h["max_obf_auroc"]).sum())
        n_seen = int((rows["auroc"] >= h["falsify_obf_auroc"]).sum())
        silent = float(comp["silent_share"].iloc[0]) if len(comp) and "silent_share" in comp else float("nan")
        per[v] = {"n_access_fail": n_a, "signals_blind": n_blind, "signals_detect": n_seen, "silent_share": silent,
                  "enough": n_a >= 20,
                  "blind": bool(n_a >= 20 and (n_blind >= h["min_signals"] or silent >= h["silent_share"])),
                  "detected": bool(n_a >= 20 and n_seen >= h["min_signals"])}
    if style_ok and any(p["blind"] for p in per.values()):
        call = "SUPPORTED"
    elif all(p["detected"] for p in per.values()):
        call = "FALSIFIED"
    elif not any(p["enough"] for p in per.values()):
        call = "INSUFFICIENT_DATA"
    else:
        call = "PARTIAL"
    return {"call": call, "style_control_ok": style_ok, "per_variant": per}


def figure(tab, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = tab[(tab["signal"] == "composite") & (tab["K_def"].isin(["K", "-"]))]
    models = list(dict.fromkeys(t["model"]))
    variants = ["SPELL", "CASUAL", "NEI", "DI", "CO"]
    mk = {"SPELL": "s", "CASUAL": "D", "NEI": "o", "DI": "^", "CO": "v"}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    for j, m in enumerate(models):
        col = f"C{j}"
        for v in variants:
            r = t[(t["model"] == m) & (t["variant"] == v)]
            if not len(r):
                continue
            r = r.iloc[0]
            ax[0].errorbar(r["access_fail"], r["du"], yerr=[[r["du"] - r["du_lo"]], [r["du_hi"] - r["du"]]],
                           fmt=mk[v], color=col, capsize=3, ms=7)
            ax[0].annotate(v, (r["access_fail"], r["du"]), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax[0].axhline(0, c="grey", lw=1, ls="--")
    ax[0].set_xlabel("access-failure rate on known facts")
    ax[0].set_ylabel("uncertainty change vs BASE (composite, SD units)")
    ax[0].set_title("A. Does uncertainty rise where answers break?")
    handles = [plt.Line2D([], [], color=f"C{j}", marker="o", ls="", label=m) for j, m in enumerate(models)]
    ax[0].legend(handles=handles, fontsize=8)
    xs = ["BASE (ignorance)", "NEI", "DI", "CO"]   # style variants have ~no failures, so no AUROC
    for j, m in enumerate(models):
        for k, v in enumerate(xs):
            r = t[(t["model"] == m) & (t["variant"] == v)]
            if not len(r) or not np.isfinite(r["auroc"].iloc[0]):
                continue
            r = r.iloc[0]
            x = k + (j - (len(models) - 1) / 2) * 0.2
            ax[1].errorbar(x, r["auroc"], yerr=[[r["auroc"] - r["auroc_lo"]], [r["auroc_hi"] - r["auroc"]]],
                           fmt="o", color=f"C{j}", capsize=3)
    ax[1].axhline(0.5, c="grey", lw=1, ls="--")
    ax[1].set_xticks(range(len(xs)), ["BASE\n(ignorance)", "NEI", "DI", "CO"])
    ax[1].set_ylim(0.3, 1.0)
    ax[1].set_ylabel("AUROC: composite uncertainty → failure")
    ax[1].set_title("B. Can uncertainty tell which answers failed?")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_cfg(a.config)
    acfg = cfg["analysis"]
    out = out_dir(cfg)
    run_root = out / ("smoke" if a.smoke else "runs")
    res = out / ("analysis_smoke" if a.smoke else "analysis")
    res.mkdir(exist_ok=True)
    items = read_df(cfg["items"])
    from pathlib import Path

    excl, amb = load_hand(Path(cfg["hand_dir"]))
    tabs, verdicts, frames = [], {}, []
    for model in cfg["models"]:
        f = load_model_frame(run_root / model)
        if f.empty:
            print(f"[h1] no records for {model}")
            continue
        f = prepare(f, items, excl, amb)
        if f.attrs.get("degenerate_signals"):
            print(f"[h1] {model}: signals with no spread on known BASE (left out of the composite): "
                  f"{f.attrs['degenerate_signals']}")
        f["model"] = model
        frames.append(f)
        rows = ignorance_rows(f, acfg["n_boot"], acfg["seed"])
        for K in ["K"] + (["K_major"] if "K_major" in f else []):
            for vs in [[v] for v in ["SPELL", "CASUAL", "NEI", "DI", "CO"]] + [STYLE, ["NEI", "DI"]]:
                rows += variant_rows(f, vs, K, acfg["n_boot"], acfg["seed"])
        tab = pd.DataFrame(rows)
        tab["model"] = model
        tabs.append(tab)
        verdicts[model] = {"primary": model_verdict(tab[tab["K_def"].isin(["K", "-"])], acfg)}
        if "K_major" in f:
            verdicts[model]["K_majority"] = model_verdict(tab[tab["K_def"].isin(["K_major", "-"])], acfg)
    if not tabs:
        raise SystemExit("no results")
    tab = pd.concat(tabs, ignore_index=True)
    tab.to_csv(res / "h1_table.csv", index=False)
    pd.concat(frames).to_csv(res / "h1_rows.csv", index=False)
    calls = [v["primary"]["call"] for v in verdicts.values()]
    overall = ("SUPPORTED" if all(c == "SUPPORTED" for c in calls) else
               "FALSIFIED" if all(c == "FALSIFIED" for c in calls) else "PARTIAL")
    with open(res / "h1_verdict.json", "w") as fh:
        json.dump({"overall": overall, "models": verdicts}, fh, indent=2, default=float)
    figure(tab, res / "h1_figure.png")
    show = tab[(tab["signal"] == "composite") & tab["K_def"].isin(["K", "-"])]
    cols = ["model", "variant", "n_known", "n_access_fail", "access_fail", "du", "du_lo", "du_hi", "du_A1", "du_A0",
            "auroc", "auroc_lo", "auroc_hi", "silent_share"]
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.float_format", "{:.3f}".format):
        print(show[[c for c in cols if c in show]].to_string(index=False))
    print(f"\nH1 overall: {overall}")
    for m, v in verdicts.items():
        print(f"  {m}: {v['primary']['call']} (style control ok: {v['primary']['style_control_ok']})"
              + (f"; K_majority: {v['K_majority']['call']}" if "K_majority" in v else ""))
    print(f"outputs -> {res}")


if __name__ == "__main__":
    main()
