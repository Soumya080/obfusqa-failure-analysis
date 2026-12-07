"""Prompt templates and output parsing.

Template A is the Search-R1 inference prompt, copied verbatim (including its typo "as your want")
so the trained Search-R1 checkpoint sees exactly its training distribution. The prompted models
get the same text, so the tag protocol is identical across all three models.

Template B is a second neutral wording, used only for the prompt-sensitivity check on Qwen.
Neither template tells the model to search more or less: the decision is what we measure.
"""
import re

from src.score import clean_prediction

TEMPLATES = {
    "A": (
        "Answer the given question. You must conduct reasoning inside <think> and </think> first every time "
        "you get new information. After reasoning, if you find you lack some knowledge, you can call a search "
        "engine by <search> query </search> and it will return the top searched results between <information> "
        "and </information>. You can search as many times as your want. If you find no further external "
        "knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed "
        "illustrations. For example, <answer> Beijing </answer>. Question: {question}\n"
    ),
    "B": (
        "You are answering a factual question. You have access to a Wikipedia search engine.\n"
        "Think inside <think> </think>. To search, write <search> your query </search>; the results will appear "
        "inside <information> </information>. You decide whether to search and how often.\n"
        "When you are ready, give only the short final answer inside <answer> </answer>.\n\n"
        "Question: {question}\n"
    ),
}

# Same wording as the interim study (config.json answer_prompt), for continuity with Table 1.
CLOSED_BOOK = "Answer the following question with only the answer. Do not explain.\n\nQuestion: {question}"

WITH_DOCS = (
    "Answer the question. The passages below may help. Reply with only the answer. Do not explain.\n\n"
    "{docs}\n\nQuestion: {question}"
)

STOP_AGENT = ["</search>", "</answer>"]

_ANS = re.compile(r"<answer>(.*?)</answer>", re.S | re.I)
_SEARCH = re.compile(r"<search>(.*?)</search>", re.S | re.I)
_THINK = re.compile(r"<think>.*?(</think>|$)", re.S | re.I)


def format_docs(docs, max_words=120):
    """Search-R1 format: 'Doc 1(Title: X) text'."""
    lines = []
    for i, d in enumerate(docs, 1):
        words = str(d.get("text", "")).split()
        text = " ".join(words[:max_words])
        lines.append(f"Doc {i}(Title: {d.get('title', '')}) {text}")
    return "\n".join(lines) if lines else "No results."


def extract_answer(text):
    """Last <answer>...</answer>; else text after a dangling <answer>; else the cleaned first line."""
    text = text or ""
    m = _ANS.findall(text)
    if m:
        return m[-1].strip()
    if "<answer>" in text.lower():
        tail = re.split(r"<answer>", text, flags=re.I)[-1]
        return clean_prediction(tail)
    return clean_prediction(_THINK.sub(" ", text))


def extract_search(text):
    m = _SEARCH.findall(text or "")
    return m[-1].strip() if m else ""


def turn_end(text):
    """How a generation turn ended: 'answer', 'search' or 'other' (length cut / no tag)."""
    s = (text or "").rstrip()
    if s.lower().endswith("</answer>"):
        return "answer"
    if s.lower().endswith("</search>"):
        return "search"
    return "other"
