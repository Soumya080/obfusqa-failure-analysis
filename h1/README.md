# H1 pilot

Question: on facts a model answers correctly, do uncertainty signals rise when an answer breaks (NEI, DI), or only
when the wording looks unusual (typos, casual register)? Preregistration: `../PREREGISTRATION_H1.md`.

| File | Role |
|---|---|
| `config_h1.json` | paths, models, decoding, decision thresholds |
| `style.py` | SPELL (deterministic typos, names protected) and CASUAL (LLM rewrite + automatic validation) |
| `signals.py` | the four signals, explained from first principles; vLLM wrapper with top-k log-probs |
| `run.py` | greedy / samples / P(True) per (item, variant), one model per process, resumable |
| `analyze.py` | z-scoring, paired uncertainty change, AUROC with item-cluster bootstrap, verdict, figure |

Order: `python -m agent.prep` -> hand-checks -> commit preregistration -> `python -m h1.make_style` ->
`python -m h1.run --model llama` / `--model qwen` -> `python -m h1.analyze`.
CPU tests: `python -m pytest -q tests/test_h1.py` (includes a planted-blind case that must come out SUPPORTED and a
planted-detected case that must come out FALSIFIED).
