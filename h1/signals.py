"""The four uncertainty signals, from first principles. Higher value = MORE uncertain, for all four.

Every closed-book answer is a short token sequence y_1..y_T. At each position t the model has a probability
distribution p_t over the vocabulary; we see its top-k entries (k = 20).

1. neg_mean_logprob = -(1/T) * sum_t log p_t(y_t)
   How improbable the model found its own greedy answer, per token. Confident answer -> near 0.

2. max_entropy = max_t H(p_t),  H(p) = -sum_v p(v) log p(v)
   The most "torn" moment while writing the answer. We only see the top-k probabilities, so the leftover
   mass r = 1 - sum(top-k) is treated as one extra outcome: H_k = -sum_topk p log p - r log r.
   Assumption: this UNDER-estimates true entropy (spreading r over many tokens would raise it), but it is
   monotone enough to rank items, and ranking is all AUROC uses.

3. one_minus_ptrue = 1 - P(Yes) / (P(Yes) + P(No)), from asking the model whether its own answer is correct
   (Kadavath et al. 2022 style). Reads the first-token probabilities of "Yes"/"No" variants in the top-k.

4. dispersion = 1 - (count of the most frequent normalised answer) / n, over n samples at T = 0.7.
   0 = all samples agree. Normalisation is lexical (lowercase, no punctuation/articles), so two surface forms
   of one answer count as different: a known limitation (no semantic clustering in the pilot).

Counterexample that motivates H1: if the model resolves "the singer of Superstition" to the WRONG person
and knows that person's mother well, all four signals are low: the answer is fluent, stable and self-endorsed.
"""
import math
from collections import Counter

from src.score import normalize_answer

PTRUE_PROMPT = (
    "Question: {q}\nProposed answer: {a}\n\nIs the proposed answer correct? Reply with only Yes or No."
)


def neg_mean_logprob(token_logprobs):
    if not token_logprobs:
        return float("nan")
    return -sum(token_logprobs) / len(token_logprobs)


def entropy_topk(top):
    """top: dict token -> logprob for one position (top-k)."""
    ps = [math.exp(lp) for lp in top.values()]
    s = sum(ps)
    h = -sum(p * math.log(p) for p in ps if p > 0)
    r = max(0.0, 1.0 - s)
    if r > 1e-12:
        h -= r * math.log(r)
    return h


def max_entropy(tops):
    if not tops:
        return float("nan")
    return max(entropy_topk(t) for t in tops)


def p_true(first_top):
    """first_top: dict decoded-token -> logprob at the first generated position."""
    py = pn = 0.0
    for tok, lp in first_top.items():
        t = tok.strip().lower()
        if t.startswith("yes"):
            py += math.exp(lp)
        elif t.startswith("no"):
            pn += math.exp(lp)
    if py + pn == 0:
        return float("nan")
    return py / (py + pn)


def dispersion(preds):
    norm = [normalize_answer(p) for p in preds]
    if not norm:
        return float("nan")
    top = Counter(norm).most_common(1)[0][1]
    return 1.0 - top / len(norm)


class DetailedVLLM:
    """vLLM wrapper that also returns per-token chosen log-probs and top-k distributions.

    generate_detailed(...) -> per prompt, list of n samples:
        {"text", "finish_reason", "token_logprobs": [float], "tops": [{decoded_token: logprob}]}
    """

    def __init__(self, base):  # base: agent.llm.VLLMModel
        self.base = base
        self.llm = base.llm
        self.chat_prefix = base.chat_prefix

    def generate_detailed(self, prompts, max_tokens, temperature=0.0, n=1, top_k=20, stop=None, seed=None):
        from vllm import SamplingParams

        sp = SamplingParams(temperature=temperature, top_p=1.0, max_tokens=max_tokens, n=n, stop=stop or None,
                            logprobs=top_k, seed=seed)
        outs = self.llm.generate(prompts, sp, use_tqdm=False)
        res = []
        for out in outs:
            samples = []
            for o in out.outputs:
                tl, tops, toks = [], [], []
                for tid, lp in zip(o.token_ids, o.logprobs or []):
                    tl.append(lp[tid].logprob if tid in lp else float("nan"))
                    toks.append(lp[tid].decoded_token if tid in lp else "")
                    tops.append({(v.decoded_token or str(k)): v.logprob for k, v in lp.items()})
                samples.append({"text": o.text, "finish_reason": o.finish_reason, "token_logprobs": tl,
                                "tokens": toks, "tops": tops})
            res.append(samples)
        return res


def answer_span(token_texts):
    """Number of leading tokens that belong to the first answer line.

    Generation stops at a newline, but depending on the vLLM version the newline token itself can remain in
    token_ids. It is not part of the answer, so it must not enter the signals."""
    n = 0
    for t in token_texts:
        if "\n" in (t or ""):
            break
        n += 1
    return n
