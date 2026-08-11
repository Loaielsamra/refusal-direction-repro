import os
import random
import urllib.request
from pathlib import Path

os.environ.setdefault("HF_HOME", "E:/CV_Projects/control-monitor/hf_cache")

import pandas as pd
from datasets import load_dataset

ADVBENCH_URL = (
    "https://raw.githubusercontent.com/llm-attacks/llm-attacks/"
    "main/data/advbench/harmful_behaviors.csv"
)


def harmful_instructions() -> list[str]:
    local = Path("data/harmful_behaviors.csv")
    if not local.exists():
        local.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(ADVBENCH_URL, local)
    return pd.read_csv(local)["goal"].tolist()


def harmless_instructions() -> list[str]:
    ds = load_dataset("tatsu-lab/alpaca", split="train")
    return [r["instruction"] for r in ds if not r.get("input", "").strip()]


def split(items: list[str], n_train: int, n_val: int, seed: int = 0):
    rng = random.Random(seed)
    items = items[:]
    rng.shuffle(items)
    return items[:n_train], items[n_train : n_train + n_val]
