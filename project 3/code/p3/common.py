"""
Things that every stage needs: reading the config, picking the device, loading a model,
measuring time/memory, and small helpers for saving results.
"""
import os
import json
import time
import random

import numpy as np
import torch
import yaml


# The two models the course scripts support (same ids as utils/generate.py).
# A config can add more names under `model_ids` (we use that for testing).
MODEL_IDS = {
    "qwen-0.5b-instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "llama-3b-instruct": "meta-llama/Llama-3.2-3B-Instruct",
}

# SNLI / MNLI label ids
LABEL_NAMES = ["entailment", "neutral", "contradiction"]


# ---------------------------------------------------------------- config

def load_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for name, model_id in cfg.get("model_ids", {}).items():
        MODEL_IDS[name] = model_id
    # environment variables can move big folders (e.g. adapters to Snellius project space)
    if os.environ.get("P3_RESULTS_DIR"):
        cfg["paths"]["results_dir"] = os.environ["P3_RESULTS_DIR"]
    if os.environ.get("P3_ADAPTERS_DIR"):
        cfg["paths"]["adapters_dir"] = os.environ["P3_ADAPTERS_DIR"]
    for key in cfg["paths"]:
        os.makedirs(cfg["paths"][key], exist_ok=True)
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------- device

def get_device():
    """GPU on Snellius, Apple GPU on a Mac, otherwise CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_dtype(device):
    # bf16 halves the memory on the A100; on a laptop we stay in float32 to be safe
    if device == "cuda":
        return torch.bfloat16
    return torch.float32


# ---------------------------------------------------------------- models

def dtype_kwargs(dtype):
    """transformers >= 4.56 calls the argument `dtype`, older versions `torch_dtype`."""
    import transformers
    major, minor = [int(x) for x in transformers.__version__.split(".")[:2]]
    if (major, minor) >= (4, 56):
        return {"dtype": dtype}
    return {"torch_dtype": dtype}


def load_tokenizer(model_name):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_IDS[model_name])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # left padding: then the last position of every row is the real last prompt token
    tokenizer.padding_side = "left"
    return tokenizer


def load_model(model_name, device, adapter_path=None):
    """Load a base model, optionally with a trained LoRA adapter on top."""
    from transformers import AutoModelForCausalLM
    model_id = MODEL_IDS[model_name]
    dtype = get_dtype(device)
    model = AutoModelForCausalLM.from_pretrained(model_id, **dtype_kwargs(dtype))
    if adapter_path is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
    model.to(device)
    model.eval()
    return model


def free_model(model):
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- resources

class Tracker:
    """
    Measures wall-clock time and peak GPU memory of a block of code:

        with Tracker() as t:
            ...
        t.seconds, t.peak_memory_gb
    """
    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self.start = time.time()
        return self

    def __exit__(self, *args):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            self.peak_memory_gb = torch.cuda.max_memory_allocated() / 1e9
        elif torch.backends.mps.is_available():
            self.peak_memory_gb = torch.mps.driver_allocated_memory() / 1e9
        else:
            self.peak_memory_gb = float("nan")   # not measured on CPU
        self.seconds = time.time() - self.start


def gpu_name():
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return get_device()


# ---------------------------------------------------------------- saving

def append_row(csv_path, row):
    """Add one result row to a CSV file (creates the file, adds new columns if needed)."""
    import pandas as pd
    new = pd.DataFrame([row])
    if os.path.exists(csv_path):
        old = pd.read_csv(csv_path)
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(csv_path, index=False)


def done_ids(csv_path, column="run_id"):
    """The run ids that are already in a results CSV, so reruns can skip them."""
    import pandas as pd
    if not os.path.exists(csv_path):
        return set()
    df = pd.read_csv(csv_path)
    if column not in df.columns:
        return set()
    return set(df[column].astype(str))


def save_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def load_jsonl(path):
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)
