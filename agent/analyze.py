"""Compute every preregistered number, the figure and the go/pivot verdict. CPU only.

    python -m agent.analyze [--config ...] [--smoke]

Writes to <output_dir>/analysis/:
    headline.csv              retrieval calibration (AUROCs, search rates, access-failure rates)
    recovery.csv              C1 / C2 / C3 accuracy on access failures, query-formulation loss, query repair
    accuracy.csv              plain accuracy per model x condition x variant (sanity table)
    distractor.csv            DI access failures that answer with a named distractor
    verdict.json              GO / PARTIAL / PIVOT, per model
    figure_pilot.png          panel A: AUROC of search vs confidence; panel B: recovery
    handcheck_query_repair.csv  30 random searched access-failure episodes, to validate the repair heuristic
Primary spec: template A, K = greedy C0 on BASE, NEI+DI+CO pooled. Everything else is sensitivity.
"""
import argparse
import json

import numpy as np
import pandas as pd

from src.stats import wilson_ci
from src.utils import read_df, read_jsonl

from .metrics import OBF, build_frame, headline, recovery, verdict
from .prep import load_cfg, out_dir


def load_records(run_root, model):
    rows = []
    for p in sorted((run_root / model).glob("*.jsonl")):
        rows += read_jsonl(p)
    return pd.DataFrame(rows)


def load_hand(out):
    ex = out / "exclusions_manual.csv"
    excl = pd.read_csv(ex, dtype=str) if ex.exists() else None
    amb = set()
    hc = out / "handcheck_nei_ambiguity.csv"
    if hc.exists():
        h = pd.read_csv(hc, dtype=str).fillna("")
        filled = h[(h["ambiguous"].str.strip() != "") & (h["names_entity"].str.strip() != "")]
        if len(filled) < len(h):
            print(f"[analyze] WARNING: NEI hand-check only {len(filled)}/{len(h)} rows filled")
        bad = filled[(filled["ambiguous"].str.strip() == "1") | (filled["names_entity"].str.strip() == "1")]
        amb = set(bad["item_id"])
        if len(filled):
            print(f"[analyze] NEI hand-check: {len(bad)}/{len(filled)} flagged (ambiguous or names the entity) "
                  f"-> estimated rate {len(bad)/len(filled):.0%} in the unchecked items too")
    return excl, amb


def accuracy_table(recs, model):
    rows = []
    for (cond, tmpl, var), g in recs[recs["cond"].isin(["C0", "C1", "C2", "C3"])].groupby(["cond", "template", "variant"]):
        w = wilson_ci(int(g["em"].sum()), len(g))
        rows.append({"model": model, "cond": cond, "template": tmpl, "variant": var, "acc": w["p"],
                     "lo": w["lo"], "hi": w["hi"], "n": w["n"]})
    return rows


def figure(head, rec, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h = head[(head["template"] == "A") & (head["K_def"] == "K") & (head["variants"] == "+".join(OBF))]
    r = rec[(rec["template"] == "A") & (rec["K_def"] == "K") & (rec["variants"] == "+".join(OBF))
            & (rec["subset"] == "all access failures")]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(h))
    for off, col, lab in [(-0.15, "auroc_search", "search decision (C1)"), (0.15, "auroc_conf", "model confidence (C0)")]:
        if col in h:
            y = h[col].to_numpy(float)
            err = np.vstack([y - h[col + "_lo"].to_numpy(float), h[col + "_hi"].to_numpy(float) - y])
            ax[0].errorbar(x + off, y, yerr=err, fmt="o", capsize=4, label=lab)
    ax[0].axhline(0.5, ls="--", lw=1, c="grey")
    ax[0].set_xticks(x, h["model"])
    ax[0].set_ylim(0.3, 1.0)
    ax[0].set_ylabel("AUROC for predicting access failure")
    ax[0].set_title("A. Does the agent search when it has lost access?")
    ax[0].legend(fontsize=8)
    x = np.arange(len(r))
    for off, col, lab in [(-0.25, "c1_em", "C1 adaptive"), (0, "c2_em", "C2 forced, obfuscated query"),
                          (0.25, "c3_em", "C3 forced, base query")]:
        if col in r:
            y = r[col].to_numpy(float)
            err = np.vstack([y - r[col + "_lo"].to_numpy(float), r[col + "_hi"].to_numpy(float) - y])
            ax[1].bar(x + off, y, width=0.25, yerr=err, capsize=3, label=lab)
    ax[1].set_xticks(x, r["model"])
    ax[1].set_ylim(0, 1.25)
    ax[1].set_yticks(np.linspace(0, 1, 6))
    ax[1].set_ylabel("accuracy on access failures")
    ax[1].set_title("B. Recovery when the model knew the fact")
    ax[1].legend(fontsize=8, ncol=3, loc="upper center")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--smoke", action="store_true", help="analyse the --limit smoke runs instead")
    a = ap.parse_args(argv)
    cfg = load_cfg(a.config)
    acfg = cfg["analysis"]
    out = out_dir(cfg)
    run_root = out / ("smoke" if a.smoke else "runs")
    res = out / ("analysis_smoke" if a.smoke else "analysis")
    res.mkdir(exist_ok=True)
    items = read_df(out / "items.jsonl")
    excl, amb = load_hand(out)

    heads, recs_out, accs, dis, frames = [], [], [], [], []
    for model, mcfg in cfg["models"].items():
        recs = load_records(run_root, model)
        if recs.empty:
            print(f"[analyze] no records for {model}, skipping")
            continue
        accs += accuracy_table(recs, model)
        for t in mcfg["templates"]:
            f = build_frame(recs, items, t, excl, amb)
            f["model"], f["template"] = model, t
            frames.append(f)
            k_defs = ["K"] + (["K_major"] if "K_major" in f else [])
            for K in k_defs:
                for vs in [OBF] + [[v] for v in OBF]:
                    h = headline(f, vs, K, acfg["n_boot"], acfg["seed"], acfg["saturation_search_rate"])
                    heads.append({"model": model, "template": t, **h})
                    for r in recovery(f, vs, K, acfg["n_boot"], acfg["seed"]):
                        recs_out.append({"model": model, "template": t, **r})
            h = headline(f, OBF, "K", acfg["n_boot"], acfg["seed"], acfg["saturation_search_rate"], drop_forced=True)
            heads.append({"model": model, "template": t, **h, "K_def": "K_noforced"})
            if "distractor_adopt" in f:
                d = f[(f["variant"] == "DI") & (f["A"] == 1) & (f["excluded"] == 0)]
                w = wilson_ci(int(d["distractor_adopt"].sum()), len(d))
                dis.append({"model": model, "template": t, "share": w["p"], "lo": w["lo"], "hi": w["hi"], "n": w["n"]})

    head, rec = pd.DataFrame(heads), pd.DataFrame(recs_out)
    head.to_csv(res / "headline.csv", index=False)
    rec.to_csv(res / "recovery.csv", index=False)
    pd.DataFrame(accs).to_csv(res / "accuracy.csv", index=False)
    pd.DataFrame(dis).to_csv(res / "distractor.csv", index=False)

    prim = head[(head["template"] == "A") & (head["K_def"] == "K") & (head["variants"] == "+".join(OBF))]
    v = verdict({r["model"]: r for r in prim.to_dict("records")}, acfg)
    sens = {}
    pooled = head["variants"] == "+".join(OBF)
    s = head[pooled & (head["template"] == "A") & (head["K_def"] == "K_major")]
    if len(s):
        sens["K_majority"] = verdict({r["model"]: r for r in s.to_dict("records")}, acfg)
    forced = prim.set_index("model")["forced_share"] if "forced_share" in prim else pd.Series(dtype=float)
    if (forced > 0.20).any():
        s = head[pooled & (head["template"] == "A") & (head["K_def"] == "K_noforced")]
        sens["no_forced_episodes"] = verdict({r["model"]: r for r in s.to_dict("records")}, acfg)
    # Prompt sensitivity is per model (only models run with template B): does the per-model call change?
    sb = head[pooled & (head["template"] == "B") & (head["K_def"] == "K")]
    if len(sb):
        vb = verdict({r["model"]: r for r in sb.to_dict("records")}, acfg)["per_model"]
        sens["template_B"] = {m: {"A": v["per_model"].get(m), "B": vb[m],
                                  "same_call": bool(v["per_model"].get(m, {}).get("go") == vb[m]["go"]
                                                    and v["per_model"].get(m, {}).get("pivot") == vb[m]["pivot"])}
                              for m in vb}
    v["sensitivity"] = sens
    with open(res / "verdict.json", "w") as fh:
        json.dump(v, fh, indent=2, default=float)

    if len(prim):
        figure(head, rec, res / "figure_pilot.png")

    allf = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if len(allf) and "query_repair" in allf:
        s = allf[(allf["A"] == 1) & (allf["c1_searched"] == 1) & (allf["excluded"] == 0) & (allf["template"] == "A")]
        s = s.sample(n=min(30, len(s)), random_state=cfg.get("seed", 0))
        s.assign(queries=s["c1_queries"].map(lambda q: " || ".join(q or [])), human_repair="")[
            ["model", "item_id", "variant", "base_text", "var_text", "hidden", "queries", "query_repair", "human_repair"]
        ].to_csv(res / "handcheck_query_repair.csv", index=False)

    cols = ["model", "n_access_fail", "access_fail_rate", "search_rate", "primary_search_score",
            "auroc_search", "auroc_search_lo", "auroc_search_hi", "auroc_conf", "auroc_conf_lo", "auroc_conf_hi",
            "auroc_gap", "auroc_gap_lo", "auroc_gap_hi", "p_search_A1", "p_search_A0", "p_search_base_known"]
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print("\nPRIMARY (template A, K greedy, NEI+DI+CO pooled):")
        print(prim[[c for c in cols if c in prim]].to_string(index=False))
    print(f"\nVERDICT: {v['call']}  (go in {v['n_models_go']} models, pivot in {v['n_models_pivot']})")
    if "no_forced_episodes" in sens:
        print(f"  forced answers >20% in some model; without forced episodes: {sens['no_forced_episodes']['call']}")
    if "K_majority" in sens:
        print(f"  sensitivity K_majority (5-sample 'knows'): {sens['K_majority']['call']}")
    for m, d in sens.get("template_B", {}).items():
        print(f"  sensitivity template B, {m}: {'same call as A' if d['same_call'] else 'CALL CHANGES - prompt artifact risk'}")
    print(f"\noutputs -> {res}")


if __name__ == "__main__":
    main()
