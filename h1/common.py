import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_cfg(path=None):
    with open(path or ROOT / "config_h1.json") as f:
        return json.load(f)


def out_dir(cfg):
    d = Path(cfg["output_dir"])
    d.mkdir(parents=True, exist_ok=True)
    return d
