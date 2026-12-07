"""Style-noise variants of the BASE question: the "answer still reachable, wording unusual" arm.

SPELL  - deterministic typos in ordinary words only. Names, capitalised spans, numbers and short words
         are never touched, so the entity stays named and the fact stays reachable.
CASUAL - an LLM rewrite into chat-style register, generated ONCE (one model) and reused for every model,
         then validated automatically: every name/number in BASE must survive, no answer leak, sane length.

Both mirror rewrite types used in "How You Ask Matters" (spelling, formality), so the control arm is
directly comparable to that paper.

    python -m h1.make_style            # writes <output_dir>/style_variants.jsonl
"""
import argparse
import random
import re

from src.score import contains_gold, normalize_answer
from src.utils import read_df, stable_hash, write_df

from .common import load_cfg, out_dir

_SPAN = re.compile(r"\b[A-Z][\w'’.\-]*(?:\s+(?:of|the|and|de|del|da|du|von|van|la|le|y)?\s*[A-Z][\w'’.\-]*)*")
_STOP = {"what", "which", "where", "when", "whose", "about", "there", "their", "this", "that", "these", "those",
         "with", "from", "into", "have", "been", "were", "does", "did", "than", "then", "also", "only", "they",
         "them", "your", "known", "name"}

CASUAL_PROMPT = (
    "Rewrite the question below in a casual, conversational style, the way a person might type it in a chat. "
    "Keep its meaning exactly the same. Keep every name, title, number and date exactly as written. "
    "Do not add hints, explanations or extra information. Output only the rewritten question.\n\n"
    "Question: {q}"
)


def protected_spans(q):
    """Character ranges that must not be changed: capitalised spans (names) and anything with a digit."""
    spans = [(m.start(), m.end()) for m in _SPAN.finditer(q)]
    spans += [(m.start(), m.end()) for m in re.finditer(r"\S*\d\S*", q)]
    return spans


def _typo(word, rng):
    inner = list(range(1, len(word) - 1))
    op = rng.choice(["swap", "drop", "double"])
    i = rng.choice(inner)
    if op == "swap" and i + 1 < len(word) - 1:
        w = word[:i] + word[i + 1] + word[i] + word[i + 2:]
    elif op == "drop":
        w = word[:i] + word[i + 1:]
    else:
        w = word[:i] + word[i] + word[i:]
    return w if w != word else word[:i] + word[i] + word[i:]


def spell_noise(q, seed, rate=0.3, max_edits=4):
    """Typos in ordinary lowercase words (len >= 4, not stopwords, outside protected spans)."""
    rng = random.Random(seed)
    prot = protected_spans(q)
    cands = []
    for m in re.finditer(r"[a-z]{4,}", q):
        if m.group().lower() in _STOP:
            continue
        if any(a <= m.start() < b or a < m.end() <= b for a, b in prot):
            continue
        cands.append(m)
    if not cands:
        return q, 0
    k = max(1, min(max_edits, round(rate * len(cands))))
    pick = sorted(rng.sample(cands, k), key=lambda m: m.start(), reverse=True)
    out = q
    for m in pick:
        out = out[: m.start()] + _typo(m.group(), rng) + out[m.end():]
    return out, k


def required_tokens(q):
    """Normalised names and numbers from BASE that a valid rewrite must keep."""
    req = []
    for a, b in protected_spans(q):
        n = normalize_answer(q[a:b])
        n = " ".join(t for t in n.split() if t not in {"what", "which", "who", "where", "when", "how", "in", "the"})
        if len(n) >= 2 and n not in req:
            req.append(n)
    return req


def validate_rewrite(base, rewrite, gold, aliases, len_ratio=(0.5, 2.5)):
    """Return (ok, reason)."""
    r = (rewrite or "").strip()
    if not r:
        return False, "empty"
    ratio = len(r) / max(1, len(base))
    if not (len_ratio[0] <= ratio <= len_ratio[1]):
        return False, f"length_ratio={ratio:.2f}"
    rn = " " + normalize_answer(r) + " "
    missing = [t for t in required_tokens(base) if (" " + t + " ") not in rn]
    if missing:
        return False, "missing:" + "|".join(missing[:3])
    if contains_gold(r, gold, aliases) and not contains_gold(base, gold, aliases):
        return False, "answer_leak"
    return True, ""


def clean_rewrite(text):
    t = (text or "").strip().strip('"').strip()
    t = re.sub(r"^(rewritten question|question)\s*:\s*", "", t, flags=re.I)
    return t.split("\n")[0].strip()


def make_style(items, llm, cfg):
    """items: DataFrame with item_id, BASE, gold, aliases. llm: has chat_prefix and generate."""
    s = cfg["style"]
    rows = []
    spell = [spell_noise(q, seed=int(stable_hash(cfg.get("seed", 0), i)[:8], 16), rate=s["spell_rate"],
                         max_edits=s["spell_max_edits"]) for i, q in zip(items["item_id"], items["BASE"])]
    prompts = [llm.chat_prefix(CASUAL_PROMPT.format(q=q)) for q in items["BASE"]]
    outs = llm.generate(prompts, max_tokens=96, temperature=0.0)
    for (i, base, gold, al), (sp, k), o in zip(items[["item_id", "BASE", "gold", "aliases"]].itertuples(index=False),
                                              spell, outs):
        cas = clean_rewrite(o[0]["text"])
        ok, why = validate_rewrite(base, cas, gold, al, tuple(s["casual_len_ratio"]))
        rows.append({"item_id": i, "SPELL": sp, "spell_edits": k, "spell_valid": int(k > 0),
                     "CASUAL": cas, "casual_valid": int(ok), "casual_reason": why})
    import pandas as pd
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    cfg = load_cfg(a.config)
    out = out_dir(cfg)
    items = read_df(cfg["items"])
    if a.limit or cfg.get("item_limit"):
        items = items.head(a.limit or cfg["item_limit"])
    from agent.llm import VLLMModel

    gen = cfg["style_generator"]
    llm = VLLMModel(cfg["models"][gen]["id"], **cfg["vllm"])
    st = make_style(items, llm, cfg)
    st["generator"] = gen
    dest = out / "style_variants.jsonl"
    if a.limit:  # smoke runs never overwrite the real file
        (out / "smoke").mkdir(exist_ok=True)
        dest = out / "smoke" / "style_variants.jsonl"
    write_df(st, dest)
    print(f"[style] {len(st)} items; SPELL valid {st['spell_valid'].sum()}, CASUAL valid {st['casual_valid'].sum()} "
          f"-> {dest}")
    bad = st[st["casual_valid"] == 0]["casual_reason"].str.split(":").str[0].value_counts()
    if len(bad):
        print("[style] CASUAL rejections:", dict(bad))


if __name__ == "__main__":
    main()
