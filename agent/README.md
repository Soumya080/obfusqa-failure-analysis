# Agent pilot

**Question:** when an agent knows a fact but an obfuscated question breaks its access to it, does the agent
notice and search? ObfusQA's paired design (every obfuscated question has a base version of the same fact) is
what makes this separable from "the model doesn't know".

Preregistration: `../PREREGISTRATION_v2.md`. Colab runner: `../notebooks/run_agent_colab.ipynb`.

| File | Role |
|---|---|
| `config_agent.json` | models, retrieval, budgets, go/pivot thresholds, Drive paths |
| `prep.py` | item table (complete items, leak flags) and hand-check sheets |
| `retrieval_server.py` | BM25 Wikipedia server, runs in its own env (Java + pyserini) |
| `retriever.py` | HTTP client with an on-disk query cache |
| `prompts.py` | Search-R1 template (A), neutral template (B), closed-book and with-docs prompts, parsing |
| `loop.py` | batched agent loop: search budget, forced answers |
| `llm.py` | vLLM wrapper (answer confidence = mean token log-prob) and a fake model for tests |
| `run.py` | C0, C0S, C1, C2, C3 for one model; resumable JSONL output |
| `metrics.py` | K / A definitions, AUROC, item-cluster bootstrap, recovery, query repair, verdict |
| `analyze.py` | all tables, figure, verdict + sensitivity checks |
| `judge.py` | LLM-judge check of exact-match scoring (agreement, Cohen's kappa) |

Order: `prep` → fill hand-check CSVs → commit preregistration → retrieval server → `run` (per model) → `judge` → `analyze`.

CPU tests: `python -m pytest -q tests/test_agent.py` (fake model and retriever; includes a planted-effect and a
planted-null check of the analysis).
