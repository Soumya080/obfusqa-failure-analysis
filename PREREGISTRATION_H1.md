# Preregistration H1: Do uncertainty signals track unreachable answers, or unfamiliar wording?

**Status:** written and committed **before** any model run of this pilot. Date: 2026-12-07.
Supersedes the agent pilot in `PREREGISTRATION_v2.md` (shelved, not deleted). Code: `h1/`.
Changes after the first run go in the change log at the bottom, with date and reason.

## 1. Question

Uncertainty-based signals are reported to be the most reliable way to decide when an LLM should retrieve
(Moskvoretskii et al., ACL 2025). Their evaluation uses original question wording only.

On facts a model demonstrably knows, two kinds of rewording should behave differently:

| | Wording looks normal | Wording looks unusual |
|---|---|---|
| **Answer reachable** | BASE | Style noise (SPELL, CASUAL) |
| **Answer may be unreachable** | NEI, DI (and CO) | - |

**H1:** style noise raises uncertainty without breaking answers, while semantic indirection (NEI, DI) breaks answers
without uncertainty separating the broken items from the intact ones.

Mechanism (hypothesis, not tested here): under NEI the model resolves the description to an entity; if it resolves
to the wrong entity it answers confidently about that entity, so output uncertainty reflects confidence in the
entity it picked, not whether the pick was right.

## 2. Data

- ObfusQA items with all four variants (from `agent/prep.py`, aliases split as in v1).
- **Style variants of BASE** (`h1/style.py`):
  - SPELL: deterministic typos in ordinary words (length >= 4, not stopwords); names, capitalised spans and anything
    containing a digit are never changed. About 30% of eligible words, 1-4 edits.
  - CASUAL: one rewrite into chat-style register by Qwen2.5-7B-Instruct (greedy), generated once and used for both
    models. Rejected automatically if any name/number of BASE is missing, if it contains the answer when BASE does
    not, or if its length is outside 0.5-2.5x BASE.
- **Exclusions (fixed before results):** automatic leak flags (variant text contains the answer), the 50-item NEI
  hand-check (ambiguous or still names the entity), `exclusions_manual.csv`, invalid style rewrites.

## 3. Models and decoding

Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct, vLLM bf16. Closed-book prompt identical to v1
("Answer the following question with only the answer. Do not explain."). Greedy answer with top-20 log-probs;
5 samples at T = 0.7; P(True) prompt on the greedy answer. Max 32 answer tokens, stop at newline.

## 4. Signals (higher = more uncertain)

1. `neg_mean_logprob`: minus the mean log-probability of the greedy answer tokens.
2. `max_entropy`: maximum over answer positions of the top-20 entropy, with leftover mass as one outcome.
3. `one_minus_ptrue`: 1 - P(Yes)/(P(Yes)+P(No)) when asked if the answer is correct.
4. `dispersion`: 1 - share of the most common normalised answer among 5 samples.

Each signal is standardised (z) by its mean and SD over known BASE rows of the same model.
`composite` = mean of the available z-scores.

## 5. Definitions

- Correct: exact match after normalisation against the gold answer or any alias.
- K (knows): BASE greedy answer correct. Sensitivity: K_major = at least 3 of 5 samples correct.
- A (access failure) on variant v: K = 1 and v answered wrong.
- du: z(v) - z(BASE) for the same item (paired uncertainty change).
- AUROC(v): how well a signal on v separates A = 1 from A = 0 among known items.
- Silent share: among A = 1, the share whose composite on v is at or below the median composite of known BASE rows.
- Ignorance AUROC (reference): on BASE, all items, signal separating wrong from right answers.

## 6. Statistics

Wilson 95% CIs for rates; item-cluster bootstrap (10,000 resamples) for du and AUROC. Power: about 130 known items
per model; with roughly half breaking under NEI, about 60 access failures, so AUROC CIs of about +/-0.1. The pilot
detects large effects only.

## 7. Decision rule (per model, K greedy)

- **Style control holds:** pooled SPELL+CASUAL access-failure rate <= 0.10 **and** composite du 95% CI above 0.
- **Blind on v (NEI or DI):** at least 20 access failures, and (AUROC <= 0.65 for at least 3 of 4 signals,
  **or** silent share >= 0.50).
- **Detected on v:** at least 20 access failures and AUROC >= 0.75 for at least 3 of 4 signals.

Per model: **SUPPORTED** if the style control holds and NEI or DI is blind; **FALSIFIED** if both NEI and DI are
detected; **INSUFFICIENT_DATA** if neither has 20 failures; otherwise **PARTIAL**.
Overall: SUPPORTED if both models are SUPPORTED; FALSIFIED if both are FALSIFIED; otherwise PARTIAL.
CO is reported descriptively and does not enter the rule.

**Consequence fixed in advance:** SUPPORTED -> propose the full study (Direction 1). FALSIFIED -> propose single-factor
ObfusQA (Option A) and report the negative result. PARTIAL -> propose the narrower claim the data support (for
example DI only), stated as such.

## 8. Known limitations

One benchmark (256 items), two 7-8B models, LLM-generated obfuscations and casual rewrites, lexical (not semantic)
dispersion, top-20 entropy approximation, and the casual rewrites come from one of the two evaluated models.

## Change log

(none yet)
