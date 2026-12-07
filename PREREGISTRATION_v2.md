# Preregistration v2: Do retrieval agents notice when obfuscation breaks access to a fact they know?

**Status:** written and committed **before** any model run of the agent pilot. Date: 2026-12-04.
Any change after the first run is logged at the bottom with its date and reason.
Code: `agent/` (this repository). Interim study (v1): `PREREGISTRATION.md`, `README.md`.

## 1. Question and hypothesis

ObfusQA pairs every obfuscated question (NEI, DI, CO) with its base question about the same fact. This
lets us separate *not knowing a fact* from *knowing it but failing to reach it from the obfuscated cue*.

**H1 (headline).** Among facts the model knows, the adaptive agent's decision to search does not track
access failure: AUROC(search decision → access failure) is near 0.5, while the model's own closed-book
confidence does track it (AUROC clearly higher).

**H2.** When the model knows the fact but fails under obfuscation, forced retrieval with the *base* query (C3)
recovers more than forced retrieval with the *obfuscated* query (C2): part of the loss is query formulation.

H1 is the go/pivot criterion. H2 is secondary.

## 2. Data

- The ObfusQA items with all four variants (BASE, NEI, DI, CO), loaded from the v1 long table
  (`long.jsonl`, aliases split; see the v1 scoring note).
- **Exclusions, fixed before running:**
  1. Automatic leak: a variant whose text contains the gold answer or an alias (whole-phrase match) is
     excluded for that variant.
  2. NEI hand-check: 50 random NEI items are labelled `ambiguous` (the description fits more than one
     entity) and `names_entity` (the description still names the hidden entity). Flagged items are
     excluded from NEI. The flagged share is reported as an estimate for the unchecked items.
  3. `exclusions_manual.csv`: any other exclusion, with a written reason, made before results are seen.

## 3. Models and retrieval

| Tag | Model | Policy |
|---|---|---|
| qwen | Qwen/Qwen2.5-7B-Instruct | prompted |
| llama | meta-llama/Llama-3.1-8B-Instruct | prompted |
| searchr1 | Search-R1 PPO checkpoint on Qwen2.5-7B-Instruct (exact HF id in `agent/config_agent.json`) | RL-trained |

vLLM, bf16, greedy decoding (temperature 0) unless stated. Retrieval: BM25 (k1 = 0.9, b = 0.4) over the
Wikipedia DPR 2018 100-word passages (pyserini prebuilt index), top-k = 3, passages truncated to 120 words,
at most 4 searches per episode.

## 4. Conditions

| Code | Condition | Variants |
|---|---|---|
| C0 | Closed-book, greedy; confidence = mean token log-prob of the answer | all 4 |
| C0S | Closed-book, 5 samples at T = 0.7 | BASE |
| C1 | Adaptive agent: Search-R1 tag protocol; the model decides whether and what to search | all 4 |
| C2 | Forced retrieval, query = the question being answered | all 4 |
| C3 | Forced retrieval, query = the BASE question; the model answers the obfuscated question | NEI, DI, CO |

C1 prompt: template A (the Search-R1 inference prompt, verbatim) for all models. Template B (a second neutral
wording) for qwen only, as a prompt-sensitivity check. Neither template encourages more or less searching.
Untagged or over-budget episodes receive a forced answer (`<answer>` appended); they are flagged and their
share is reported.

## 5. Definitions

For model *m*, item *i*, obfuscated variant *v*:

- **Correct:** exact match after normalisation (lowercase, no punctuation or articles) against the gold
  answer or any alias.
- **K_i (knows):** BASE correct in C0. Robustness check: K_major_i = at least 3 of 5 C0S samples correct.
- **A_iv (access failure):** K_i = 1 and v wrong in C0.
- **R_iv (searched):** at least one search call in C1.
- **Query repair:** some C1 query contains a capitalised span from the BASE question that is absent from v
  (a heuristic for "the agent de-obfuscated before searching"; validated by hand on 30 episodes).
- **Distractor adoption (DI):** the wrong C0 answer appears in the DI text and not in the BASE text.

## 6. Metrics (population: K = 1, not excluded; NEI+DI+CO pooled is primary, each variant reported separately)

1. Access-failure rate P(A = 1 | K = 1), Wilson 95% CI.
2. **AUROC(R → A)** (the search decision as a classifier of access failure) and **AUROC(−conf → A)**.
   Their difference (gap = conf − search) is the headline quantity. If the agent searches on more than 90% of
   rows, R is replaced by the number of searches as the primary search score (a binary score that is almost
   always 1 cannot rank anything). Both versions are reported regardless.
3. P(R = 1 | A = 1), P(R = 1 | A = 0), P(R = 1 | BASE, K = 1).
4. Recovery among A = 1: accuracy in C1, C2 and C3; query-formulation loss = acc(C3) − acc(C2), on all access
   failures and on the retrievable subset (C3 passages contain the answer).
5. Query-repair rate among searched access failures; distractor-adoption share among DI access failures.

## 7. Statistics

- All CIs are 95%. Rates: Wilson. AUROCs, gaps and paired differences: cluster bootstrap over **items**,
  10,000 resamples (an item can contribute up to 3 rows when variants are pooled).
- Paired accuracy comparisons: exact McNemar.
- **Power:** roughly 130 known items per model and about 60–70 access failures. A proportion on n ≈ 65 has a
  CI of about ±12 points. The pilot is designed to detect large effects and to estimate direction, not to
  establish small ones.

## 8. Decision rule (primary specification: template A, K greedy, NEI+DI+CO pooled)

Per model, **go** if all hold: at least 40 access failures; AUROC(search) ≤ 0.65; gap ≥ 0.10 (point estimates,
with CIs reported). **Pivot** if AUROC(search) ≥ 0.80.

- **GO:** go in at least 2 of 3 models → pursue H1 at full scale.
- **PIVOT:** pivot in at least 2 of 3 models → the headline is dropped; the C0–C3 decomposition is kept as a
  measurement protocol (smaller paper).
- **PARTIAL:** anything else → report which models/variants carry the effect.

Sensitivity (reported, not decisive): K_major instead of K; template B for qwen (does the per-model call change?).

## 9. Validity checks

- Scoring: an LLM judge (Qwen2.5-7B-Instruct) re-scores 50 random C0/C1 predictions. Agreement and Cohen's kappa
  are reported; every disagreement is hand-labelled and the human label is final.
- Retrieval sanity: before the full run, C3 retrieval on 30 items; report how often the passages contain the answer.
- Forced-answer share per model; if above 20%, rerun the headline without forced episodes as a sensitivity check.

## 10. What is out of scope for the pilot

More models, chain-of-thought variants, dense retrievers, a second corpus, training. Each would double the cost
without bearing on the go/pivot decision.

## Change log

(none yet)
