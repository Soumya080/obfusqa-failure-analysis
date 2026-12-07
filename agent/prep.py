"""Build the item table and the hand-check sheets. CPU only.

    python -m agent.prep [--config agent/config_agent.json]

Reads the long table written by the interim notebook (one row per item x condition, aliases already
split), keeps items that have all four variants, and writes to <output_dir>:

    items.jsonl                    one row per item: texts for BASE/NEI/DI/CO, gold, aliases, leak flags
    handcheck_nei_ambiguity.csv    random NEI items to hand-label (ambiguous? does it name the entity?)
    exclusions_manual.csv          template: item_id, variant, exclude (0/1), reason

Hand-check rule (preregistered): an NEI item is excluded if the indirect description fits more than one
entity, OR if it still names the entity it was meant to hide. Fill the CSV BEFORE looking at model results.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from src.score import contains_gold
from src.utils import read_df, write_df

VARIANTS = ["BASE", "NEI", "DI", "CO"]
ROOT = Path(__file__).resolve().parent


def load_cfg(path=None):
    with open(path or ROOT / "config_agent.json") as f:
        return json.load(f)


def out_dir(cfg):
    d = Path(cfg["output_dir"])
    d.mkdir(parents=True, exist_ok=True)
    return d


def build_items(long, limit=None):
    long = long.copy()
    long["aliases"] = long["aliases"].map(lambda a: list(a) if isinstance(a, (list, tuple)) else [])
    piv = long.pivot_table(index="item_id", columns="condition", values="text", aggfunc="first")
    piv = piv.dropna(subset=VARIANTS)
    gold = long.drop_duplicates("item_id").set_index("item_id")[["gold", "aliases"]]
    items = piv[VARIANTS].join(gold, how="inner").reset_index()
    items = items.sort_values("item_id").reset_index(drop=True)
    if limit:
        items = items.head(int(limit))
    # Automatic leak flag: the variant text literally contains the gold answer or an alias.
    for v in ["NEI", "DI", "CO"]:
        items[f"leak_{v}"] = [int(contains_gold(t, g, a)) for t, g, a in zip(items[v], items["gold"], items["aliases"])]
    return items


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    cfg = load_cfg(a.config)
    out = out_dir(cfg)
    long = read_df(cfg["long_table"])
    items = build_items(long, cfg.get("item_limit"))
    write_df(items, out / "items.jsonl")
    print(f"[prep] {len(items)} complete items -> {out/'items.jsonl'}")
    for v in ["NEI", "DI", "CO"]:
        print(f"[prep] auto leak flags {v}: {items[f'leak_{v}'].sum()} / {len(items)}")

    hc = out / "handcheck_nei_ambiguity.csv"
    if not hc.exists():
        n = min(cfg.get("handcheck_n", 50), len(items))
        s = items.sample(n=n, random_state=cfg.get("seed", 0))
        pd.DataFrame({"item_id": s["item_id"], "BASE": s["BASE"], "NEI": s["NEI"],
                      "gold": s["gold"], "ambiguous": "", "names_entity": "", "notes": ""}).to_csv(hc, index=False)
        print(f"[prep] wrote {hc}: fill 'ambiguous' and 'names_entity' with 0/1 BEFORE running models")
    ex = out / "exclusions_manual.csv"
    if not ex.exists():
        pd.DataFrame(columns=["item_id", "variant", "exclude", "reason"]).to_csv(ex, index=False)
        print(f"[prep] wrote empty {ex} (add rows for any item/variant to drop, with a reason)")


if __name__ == "__main__":
    main()
