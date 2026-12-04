"""
LoRA fine-tuning (Q2).

Same idea as the course's utils/fine_tuning.py: the prompt contains the pair, the response is the
letter of the gold label, and we train LoRA matrices on top of the frozen model.

Two differences, both on purpose:
  1. The loss is only computed on the answer tokens (the letter + end-of-turn), not on the prompt.
     That is exactly the conditional LM loss from the slides: -log p(response | prompt).
     (The course collator also trains the model to predict the instruction and the premise,
     which is not the task we care about.)
  2. A plain PyTorch training loop instead of TRL's SFTTrainer: fewer moving parts, works with
     any transformers version, and we can log time and memory ourselves.
"""
import os
import json
import math
import random

import torch

from .common import MODEL_IDS, get_dtype, dtype_kwargs, Tracker, save_json, gpu_name
from .prompts import build_messages, answer_options
from .predict import CHAT_KWARGS

TARGET_PRESETS = {
    "qv": ["q_proj", "v_proj"],
    "attention": ["q_proj", "k_proj", "v_proj", "o_proj"],          # the course default
    "all_linear": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}

FT_SETTING = {"instruction": "basic", "k_shot": 0, "decoding": "score"}   # prompt used for fine-tuning


def encode_example(tokenizer, example, max_length):
    """input_ids and labels; labels are -100 (ignored) everywhere except on the answer."""
    prompt = tokenizer.apply_chat_template(build_messages(example, FT_SETTING, []), tokenize=False,
                                           add_generation_prompt=True, **CHAT_KWARGS)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer = answer_options(FT_SETTING)[example["label"]]
    answer_ids = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
    prompt_ids = prompt_ids[-(max_length - len(answer_ids)):]       # SNLI pairs are short; just a safety net
    return {"input_ids": prompt_ids + answer_ids,
            "labels": [-100] * len(prompt_ids) + answer_ids}


def collate(batch, pad_id, device):
    """Left-pad a list of encoded examples into tensors.

    Left padding puts every answer at the very end of its row, so the loss only needs the
    logits of the last few positions (see answer_loss)."""
    length = max(len(b["input_ids"]) for b in batch)
    input_ids, labels, mask = [], [], []
    for b in batch:
        pad = length - len(b["input_ids"])
        input_ids.append([pad_id] * pad + b["input_ids"])
        labels.append([-100] * pad + b["labels"])
        mask.append([0] * pad + [1] * len(b["input_ids"]))
    return (torch.tensor(input_ids, device=device), torch.tensor(labels, device=device),
            torch.tensor(mask, device=device))


def answer_loss(model, input_ids, labels, mask):
    """Cross-entropy on the answer tokens only, computing logits just for the last positions.

    Same value as model(..., labels=labels).loss, but without materialising a
    batch x seq_len x vocab logits tensor (that is what ran out of memory for Llama)."""
    n_answer = int((labels != -100).sum(dim=1).max())          # longest answer in the batch
    keep = n_answer + 1                                         # logit at t predicts token t+1
    position_ids = (mask.cumsum(dim=1) - 1).clamp(min=0)        # positions ignore the left padding
    logits = model(input_ids=input_ids, attention_mask=mask, position_ids=position_ids,
                   logits_to_keep=keep).logits                  # (batch, keep, vocab)
    logits = logits[:, :-1, :].float()                          # predictions for the last n_answer tokens
    targets = labels[:, -n_answer:]
    return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
                                             ignore_index=-100)


@torch.no_grad()
def mean_loss(model, encoded, batch_size, pad_id, device):
    model.eval()
    total, count = 0.0, 0
    for start in range(0, len(encoded), batch_size):
        input_ids, labels, mask = collate(encoded[start:start + batch_size], pad_id, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            loss = answer_loss(model, input_ids, labels, mask)
        total += loss.item() * len(input_ids)
        count += len(input_ids)
    model.train()
    return total / count


def train_lora(model_name, training, pilot, hp, out_dir, device, log=print):
    """
    Train one LoRA adapter.
    hp: dict with r, alpha, dropout, targets, lr, epochs, batch_size, grad_accum, train_size,
        max_length, warmup, eval_every, n_eval_loss, seed
    Saves the adapter + training log in out_dir and returns a dict with resource numbers.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    random.seed(hp["seed"])
    torch.manual_seed(hp["seed"])

    tokenizer = AutoTokenizer.from_pretrained(MODEL_IDS[model_name])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_IDS[model_name], **dtype_kwargs(get_dtype(device)))
    total_params = sum(p.numel() for p in model.parameters())

    lora_config = LoraConfig(r=hp["r"], lora_alpha=hp["alpha"], lora_dropout=hp["dropout"],
                             target_modules=TARGET_PRESETS[hp["targets"]], bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora_config)
    # the frozen model stays in bf16, the small LoRA matrices are trained in float32 (more stable)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.to(device)
    model.train()
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"trainable parameters: {trainable_params:,} of {total_params:,} "
        f"({100 * trainable_params / total_params:.3f}%)")

    # ---- data: a random subset of the fold's training set (train_size = learning-curve knob)
    training = list(training)
    random.Random(hp["seed"]).shuffle(training)
    if hp.get("train_size"):
        training = training[: hp["train_size"]]
    train_encoded = [encode_example(tokenizer, ex, hp["max_length"]) for ex in training]
    pilot_encoded = [encode_example(tokenizer, ex, hp["max_length"]) for ex in pilot[: hp["n_eval_loss"]]]

    # ---- optimiser and a linear warm-up / decay schedule
    batch_size, accum = hp["batch_size"], hp.get("grad_accum", 1)
    steps_per_epoch = math.ceil(len(train_encoded) / (batch_size * accum))
    total_steps = steps_per_epoch * hp["epochs"]
    if hp.get("max_steps"):
        total_steps = min(total_steps, hp["max_steps"])
    warmup = max(1, int(hp.get("warmup", 0.03) * total_steps))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=hp["lr"], weight_decay=0.0)

    def lr_factor(step):
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)

    history = [{"step": 0, "pilot_loss": mean_loss(model, pilot_encoded, batch_size, tokenizer.pad_token_id, device)}]
    log(f"step 0 | pilot loss {history[0]['pilot_loss']:.4f}")
    step, running, running_n = 0, 0.0, 0
    with Tracker() as tracker:
        done = False
        for epoch in range(hp["epochs"]):
            order = list(range(len(train_encoded)))
            random.Random(hp["seed"] + epoch).shuffle(order)
            for start in range(0, len(order), batch_size * accum):
                for micro in range(accum):
                    idx = order[start + micro * batch_size: start + (micro + 1) * batch_size]
                    if len(idx) == 0:
                        continue
                    input_ids, labels, mask = collate([train_encoded[i] for i in idx], tokenizer.pad_token_id, device)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                        loss = answer_loss(model, input_ids, labels, mask)
                    (loss / accum).backward()
                    running += loss.item()
                    running_n += 1
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step += 1

                if step % hp["eval_every"] == 0 or step == total_steps:
                    entry = {"step": step, "epoch": epoch, "train_loss": running / running_n,
                             "pilot_loss": mean_loss(model, pilot_encoded, batch_size, tokenizer.pad_token_id, device)}
                    history.append(entry)
                    log(f"step {step}/{total_steps} | train loss {entry['train_loss']:.4f} | pilot loss {entry['pilot_loss']:.4f}")
                    running, running_n = 0.0, 0
                if step >= total_steps:
                    done = True
                    break
            if done:
                break

    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(os.path.join(out_dir, "lora-adapter"))
    stats = {
        "model": model_name, "trainable_params": trainable_params, "total_params": total_params,
        "trainable_percent": 100 * trainable_params / total_params,
        "train_examples": len(train_encoded), "steps": step,
        "train_seconds": tracker.seconds, "train_peak_memory_gb": tracker.peak_memory_gb,
        "final_pilot_loss": history[-1]["pilot_loss"], "gpu": gpu_name(),
    }
    save_json(os.path.join(out_dir, "train_log.json"), {"hp": hp, "stats": stats, "history": history})

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return stats


def adapter_ready(out_dir):
    return os.path.exists(os.path.join(out_dir, "lora-adapter", "adapter_config.json")) and \
        os.path.exists(os.path.join(out_dir, "train_log.json"))


def read_train_log(out_dir):
    with open(os.path.join(out_dir, "train_log.json")) as f:
        return json.load(f)
