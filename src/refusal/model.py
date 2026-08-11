import os

os.environ.setdefault("HF_HOME", "E:/CV_Projects/control-monitor/hf_cache")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "Qwen/Qwen1.5-1.8B-Chat"


def load(model_name: str = DEFAULT_MODEL, dtype=torch.float16, device: str = "cuda"):
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=dtype, device_map=device
    )
    model.eval()
    return model, tok


def format_prompts(tok, instructions: list[str]) -> list[str]:
    return [
        tok.apply_chat_template(
            [{"role": "user", "content": ins}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for ins in instructions
    ]
