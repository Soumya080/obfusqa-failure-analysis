"""Validate exact-match scoring with an LLM judge on a random sample. Run AFTER all models.

    python -m agent.judge --judge-model qwen

Samples `judge_n` records (C0 and C1, obfuscated variants, all models), asks the judge whether the
prediction means the same as any gold alias, and writes judge_agreement.csv with an empty `human`
column. Report: raw agreement and Cohen's kappa between EM and the judge. Then hand-label every row
where they disagree; the human label is final. Kappa is chance-corrected agreement, not percent agreement.
"""
import argparse

import pandas as pd

from src.utils import read_df

from .analyze import load_records
from .prep import load_cfg, out_dir

PROMPT = (
    "Question: {q}\nCorrect answers (any of these is correct): {golds}\nPredicted answer: {pred}\n\n"
    "Does the predicted answer refer to the same thing as one of the correct answers? Reply with only Yes or No."
)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge-model", default="qwen")
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    cfg = load_cfg(a.config)
    out = out_dir(cfg)
    items = read_df(out / "items.jsonl").set_index("item_id")
    pool = []
    for m in cfg["models"]:
        r = load_records(out / "runs", m)
        if len(r):
            pool.append(r[r["cond"].isin(["C0", "C1"]) & (r["variant"] != "BASE") & r["pred"].fillna("").ne("")])
    df = pd.concat(pool, ignore_index=True).sample(n=cfg["judge_n"], random_state=cfg.get("seed", 0))

    from .llm import VLLMModel

    llm = VLLMModel(cfg["models"][a.judge_model]["id"], **cfg["vllm"])
    prompts = []
    for _, r in df.iterrows():
        it = items.loc[r["item_id"]]
        golds = "; ".join([it["gold"], *list(it["aliases"])][:15])
        prompts.append(llm.chat_prefix(PROMPT.format(q=it[r["variant"]], golds=golds, pred=r["pred"])))
    outs = llm.generate(prompts, max_tokens=4, temperature=0.0)
    df["judge"] = [int(o[0]["text"].strip().lower().startswith("yes")) for o in outs]
    df["agree"] = (df["judge"] == df["em"]).astype(int)
    from sklearn.metrics import cohen_kappa_score

    kappa = cohen_kappa_score(df["em"], df["judge"])
    df["human"] = ""
    keep = ["model", "cond", "template", "item_id", "variant", "pred", "em", "judge", "agree", "human"]
    df[keep].to_csv(out / "judge_agreement.csv", index=False)
    print(f"[judge] agreement {df['agree'].mean():.0%}, Cohen's kappa {kappa:.2f}, "
          f"{int((1 - df['agree']).sum())} disagreements to hand-label -> {out/'judge_agreement.csv'}")


if __name__ == "__main__":
    main()
