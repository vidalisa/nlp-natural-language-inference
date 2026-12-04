"""
The experiment stages. Every stage
  - reads its settings from the config (small.yaml on the laptop, full.yaml on Snellius),
  - writes one row per finished run to a CSV in results/<profile>/,
  - skips runs that are already in that CSV, so a crashed or timed-out job can simply be resubmitted.

Stages:
  prompting  Q1  zero-/few-shot sweeps, evaluated on the 2,000 SNLI pilot pairs
  finetune   Q2  LoRA hyperparameter sweep, trained on fold 0 and evaluated on the pilot pairs
  final      Q3+Q4  the chosen systems on the CV folds (same folds as Projects 1-2)
                  and on the robustness sets (SNLI test, MNLI, HANS, paraphrases)
Settings are chosen on the pilot pairs only; the CV folds and the robustness sets are used for reporting.
"""
import os
import json
import itertools

import pandas as pd

from .common import (load_tokenizer, load_model, free_model, Tracker, append_row, done_ids,
                     save_jsonl, save_json, gpu_name)
from .data import load_data, fold_sets
from .prompts import DemoSelector
from .predict import Predictor, metrics
from .finetune import train_lora, adapter_ready, read_train_log
from .paraphrase import paraphrase_variants

# ---------------------------------------------------------------- settings

DEFAULT_SETTING = {"instruction": "basic", "k_shot": 0, "selection": "balanced", "draw_seed": 0,
                   "order_seed": 0, "decoding": "score", "temperature": None, "top_p": None, "n_samples": 1}


def normalise(setting):
    """Fill in defaults and blank out fields that don't matter, so equal settings get equal ids."""
    s = dict(DEFAULT_SETTING)
    s.update(setting)
    if s["k_shot"] == 0:
        s["selection"], s["draw_seed"], s["order_seed"] = "none", 0, 0
    if s["selection"] == "similar":
        s["draw_seed"] = 0
    if s["decoding"] != "sample":
        s["temperature"], s["top_p"], s["n_samples"] = None, None, 1
    return s


def setting_id(s):
    parts = [s["instruction"], f"k{s['k_shot']}", s["selection"], f"d{s['draw_seed']}", f"o{s['order_seed']}", s["decoding"]]
    if s["decoding"] == "sample":
        parts += [f"t{s['temperature']}", f"p{s['top_p']}", f"n{s['n_samples']}"]
    return "-".join(str(p) for p in parts)


def expand_group(group):
    """{"k_shot": [0, 3], "instruction": ["basic"]} -> every combination as a list of settings."""
    keys, values = [], []
    for key, value in group.items():
        if key in ["name", "models"]:
            continue
        keys.append(key)
        values.append(value if isinstance(value, list) else [value])
    settings = []
    for combination in itertools.product(*values):
        settings.append(normalise(dict(zip(keys, combination))))
    return settings


def selected_models(models, only):
    if only is None:
        return models
    return [m for m in models if m in only]


# ---------------------------------------------------------------- Q1: prompting sweeps

def run_prompting(cfg, device, only_models=None):
    pcfg = cfg["prompting"]
    data = load_data(cfg)
    pilot = data["pilot"][: pcfg["n_eval"]]
    demo_pool, _ = fold_sets(data, seed=cfg["data"]["cv_seeds"][0], fold=0)
    selector = DemoSelector(demo_pool)
    out_dir = os.path.join(cfg["paths"]["results_dir"], "prompting")
    csv_path = os.path.join(out_dir, "prompting.csv")
    os.makedirs(out_dir, exist_ok=True)

    for model_name in selected_models(pcfg["models"], only_models):
        # all settings of all groups for this model (duplicates removed)
        todo = []
        for group in pcfg["groups"]:
            if "models" in group and model_name not in group["models"]:
                continue
            for s in expand_group(group):
                todo.append((group["name"], s))
        finished = done_ids(csv_path)
        remaining = [(g, s) for g, s in todo if f"{model_name}|{setting_id(s)}" not in finished]
        print(f"\n=== {model_name}: {len(todo)} settings, {len(remaining)} still to run")
        if not remaining:
            continue

        tokenizer = load_tokenizer(model_name)
        model = load_model(model_name, device)
        predictor = Predictor(model, tokenizer, device)
        seen = set()
        for group_name, s in remaining:
            run_id = f"{model_name}|{setting_id(s)}"
            if run_id in seen:
                continue
            seen.add(run_id)
            demos = selector.demos_for(pilot, s)
            with Tracker() as t:
                rows, prompt_tokens = predictor.predict(pilot, s, demos, batch_size=pcfg["batch_size"])
            m = metrics(rows)
            save_jsonl(os.path.join(out_dir, "predictions", model_name, setting_id(s) + ".jsonl"), rows)
            # demo labels in the order shown, to study order effects (e.g. recency bias) later
            demo_labels = "" if s["k_shot"] == 0 or s["selection"] == "similar" else "".join(str(d["label"]) for d in demos[0])
            row = {"run_id": run_id, "group": group_name, "model": model_name, **s, **m,
                   "demo_labels": demo_labels, "seconds": t.seconds, "peak_memory_gb": t.peak_memory_gb,
                   "prompt_tokens": prompt_tokens, "gpu": gpu_name()}
            append_row(csv_path, row)
            print(f"{setting_id(s):45s} acc {m['accuracy']:.3f}  f1 {m['macro_f1']:.3f}  "
                  f"invalid {m['invalid_rate']:.3f}  ({t.seconds:.0f}s)")
        free_model(model)


# ---------------------------------------------------------------- Q2: LoRA sweep

def lora_hp(cfg, override, model_name=None):
    hp = dict(cfg["finetune"]["base"])
    # per-model settings, e.g. smaller micro-batches for Llama (same effective batch size)
    hp.update(cfg["finetune"].get("model_overrides", {}).get(model_name, {}))
    hp.update(override)
    return hp


def run_finetune(cfg, device, only_models=None):
    fcfg = cfg["finetune"]
    data = load_data(cfg)
    training, _ = fold_sets(data, seed=cfg["data"]["cv_seeds"][0], fold=0)
    pilot = data["pilot"][: fcfg["n_eval"]]
    out_dir = os.path.join(cfg["paths"]["results_dir"], "finetune")
    csv_path = os.path.join(out_dir, "finetune.csv")
    os.makedirs(out_dir, exist_ok=True)

    for model_name in selected_models(fcfg["models"], only_models):
        for entry in fcfg["sweep"]:
            if "models" in entry and model_name not in entry["models"]:
                continue
            name = entry["name"]
            run_id = f"{model_name}|{name}"
            if run_id in done_ids(csv_path):
                continue
            override = {k: v for k, v in entry.items() if k not in ["name", "models"]}
            hp = lora_hp(cfg, override, model_name)
            adapter_dir = os.path.join(cfg["paths"]["adapters_dir"], "sweep", model_name, name)
            print(f"\n=== LoRA {run_id}: {override}")
            if adapter_ready(adapter_dir):
                stats = read_train_log(adapter_dir)["stats"]
            else:
                stats = train_lora(model_name, training, pilot, hp, adapter_dir, device)
            # keep a copy of the loss curves next to the results (adapters may live elsewhere)
            save_json(os.path.join(out_dir, "train_logs", f"{model_name}__{name}.json"), read_train_log(adapter_dir))

            # pilot accuracy of the fine-tuned model (0-shot prompt, scoring the 3 letters)
            row_metrics, inference = evaluate_adapter(cfg, model_name, adapter_dir, pilot, device)
            row = {"run_id": run_id, "model": model_name, "name": name, **hp, **stats, **row_metrics, **inference}
            append_row(csv_path, row)
            print(f"{name}: pilot acc {row_metrics['accuracy']:.3f} | {stats['trainable_params']:,} trainable "
                  f"| {stats['train_seconds'] / 60:.1f} min | {stats['train_peak_memory_gb']:.1f} GB")


FT_PREDICT_SETTING = normalise({"instruction": "basic", "k_shot": 0, "decoding": "score"})


def evaluate_adapter(cfg, model_name, adapter_dir, examples, device):
    tokenizer = load_tokenizer(model_name)
    model = load_model(model_name, device, adapter_path=os.path.join(adapter_dir, "lora-adapter"))
    predictor = Predictor(model, tokenizer, device)
    with Tracker() as t:
        rows, _ = predictor.predict(examples, FT_PREDICT_SETTING, [[] for _ in examples],
                                    batch_size=cfg["prompting"]["batch_size"])
    free_model(model)
    return metrics(rows), {"inference_seconds": t.seconds, "inference_peak_memory_gb": t.peak_memory_gb}


# ---------------------------------------------------------------- Q3 + Q4: final systems

def best_setting(cfg, model_name, kind):
    """The best prompting setting on the pilot pairs: kind = "zero_shot" or "few_shot"."""
    path = os.path.join(cfg["paths"]["results_dir"], "prompting", "prompting.csv")
    if not os.path.exists(path):
        raise FileNotFoundError("Run the prompting stage first (the final stage picks the best setting from it).")
    df = pd.read_csv(path)
    df = df[df["model"] == model_name]
    df = df[df["k_shot"] == 0] if kind == "zero_shot" else df[df["k_shot"] > 0]
    if len(df) == 0:
        raise ValueError(f"no {kind} results for {model_name} in {path}")
    best = df.sort_values("accuracy", ascending=False).iloc[0]
    s = {}
    for key in DEFAULT_SETTING:
        value = best[key]
        s[key] = None if pd.isna(value) else value
    s["k_shot"] = int(s["k_shot"])
    s["draw_seed"], s["order_seed"], s["n_samples"] = int(s["draw_seed"]), int(s["order_seed"]), int(s["n_samples"])
    print(f"{model_name} best {kind}: {setting_id(normalise(s))} (pilot acc {best['accuracy']:.3f})")
    return normalise(s)


def best_lora(cfg, model_name):
    path = os.path.join(cfg["paths"]["results_dir"], "finetune", "finetune.csv")
    if not os.path.exists(path):
        raise FileNotFoundError("Run the finetune stage first (the final stage picks the best LoRA config from it).")
    df = pd.read_csv(path)
    df = df[df["model"] == model_name].sort_values("accuracy", ascending=False)
    name = df.iloc[0]["name"]
    print(f"{model_name} best LoRA config: {name} (pilot acc {df.iloc[0]['accuracy']:.3f})")
    return name


def robustness_sets(cfg, data):
    f = cfg["final"]
    sets = {
        "snli_test": data["test"][: f["n_snli_test"]],
        "mnli_matched": data["mnli_matched"][: f["n_mnli"]],
        "mnli_mismatched": data["mnli_mismatched"][: f["n_mnli"]],
        "hans": data["hans"][: f["n_hans"]],
    }
    paraphrased = paraphrase_variants(cfg)
    if paraphrased is None:
        print("(no paraphrases yet: run the paraphrase stage to include them)")
    else:
        sets["paraphrases"] = paraphrased
    return sets


def run_final(cfg, device, only_models=None):
    fcfg = cfg["final"]
    data = load_data(cfg)
    out_dir = os.path.join(cfg["paths"]["results_dir"], "final")
    csv_path = os.path.join(out_dir, "final.csv")
    os.makedirs(out_dir, exist_ok=True)
    robust = robustness_sets(cfg, data)

    for system in fcfg["systems"]:
        model_name = system["model"]
        if only_models is not None and model_name not in only_models:
            continue
        name = system["name"]
        uses_lora = "lora" in system
        if uses_lora:
            lora_name = best_lora(cfg, model_name) if system["lora"] == "best" else system["lora"]
            hp = lora_hp(cfg, lora_override(cfg, lora_name), model_name)
            setting = FT_PREDICT_SETTING
        elif isinstance(system["setting"], str):
            setting = best_setting(cfg, model_name, system["setting"])
        else:
            setting = normalise(system["setting"])
        cv_seeds = system.get("cv_seeds", fcfg["cv_seeds"])
        # zero-shot predictions don't depend on the fold, so we compute every example once
        cache = {} if (setting["k_shot"] == 0 and not uses_lora) else None
        print(f"\n=== system {name}: {model_name} | {setting_id(setting)}" + (f" + LoRA {lora_name}" if uses_lora else ""))

        tokenizer = load_tokenizer(model_name)
        model = None          # loaded only when there is something left to run
        for seed in cv_seeds:
            for fold in fcfg["folds"]:
                eval_sets = {"snli_cv": None}
                if seed == fcfg["robustness_seed"]:
                    eval_sets.update(robust)
                finished = done_ids(csv_path)
                todo = [e for e in eval_sets if f"{name}|{e}|{seed}|{fold}" not in finished]
                if not todo:
                    continue
                training, validation = fold_sets(data, seed, fold)
                if fcfg.get("max_cv"):
                    validation = validation[: fcfg["max_cv"]]
                eval_sets["snli_cv"] = validation

                if uses_lora:
                    adapter_dir = os.path.join(cfg["paths"]["adapters_dir"], "final", model_name, lora_name, f"s{seed}_f{fold}")
                    if not adapter_ready(adapter_dir):
                        print(f"training LoRA for seed {seed} fold {fold}")
                        stats = train_lora(model_name, training, data["pilot"], {**hp, "seed": seed}, adapter_dir, device)
                    else:
                        stats = read_train_log(adapter_dir)["stats"]
                    model = load_model(model_name, device, adapter_path=os.path.join(adapter_dir, "lora-adapter"))
                elif model is None:
                    model = load_model(model_name, device)
                predictor = Predictor(model, tokenizer, device)
                selector = DemoSelector(training)

                for eval_name in todo:
                    examples = eval_sets[eval_name]
                    with Tracker() as t:
                        rows, prompt_tokens = predict_with_cache(predictor, selector, examples, setting, cache,
                                                                 cfg["prompting"]["batch_size"])
                    m = metrics(rows, binary=(eval_name == "hans"))
                    save_jsonl(os.path.join(out_dir, "predictions", name, eval_name, f"s{seed}_f{fold}.jsonl"), rows)
                    row = {"run_id": f"{name}|{eval_name}|{seed}|{fold}", "system": name, "model": model_name,
                           "eval_set": eval_name, "seed": seed, "fold": fold, "setting": setting_id(setting),
                           "lora": lora_name if uses_lora else "", **m, "seconds": t.seconds,
                           "peak_memory_gb": t.peak_memory_gb, "prompt_tokens": prompt_tokens, "gpu": gpu_name()}
                    if uses_lora:
                        row["train_seconds"] = stats["train_seconds"]
                        row["train_peak_memory_gb"] = stats["train_peak_memory_gb"]
                        row["trainable_params"] = stats["trainable_params"]
                    append_row(csv_path, row)
                    print(f"  seed {seed} fold {fold} {eval_name:16s} acc {m['accuracy']:.3f} "
                          f"invalid {m['invalid_rate']:.3f} ({t.seconds:.0f}s)")
                if uses_lora:
                    free_model(model)
                    model = None
        if model is not None:
            free_model(model)


def lora_override(cfg, lora_name):
    for entry in cfg["finetune"]["sweep"]:
        if entry["name"] == lora_name:
            return {k: v for k, v in entry.items() if k not in ["name", "models"]}
    raise ValueError(f"LoRA config {lora_name} is not in finetune.sweep")


def predict_with_cache(predictor, selector, examples, setting, cache, batch_size):
    """Predict, but reuse earlier predictions of the same example when `cache` is a dict (zero-shot)."""
    if cache is None:
        return predictor.predict(examples, setting, selector.demos_for(examples, setting), batch_size=batch_size)
    missing = [ex for ex in examples if ex["id"] not in cache]
    prompt_tokens = 0
    if missing:
        new_rows, prompt_tokens = predictor.predict(missing, setting, [[] for _ in missing], batch_size=batch_size)
        for r in new_rows:
            cache[r["id"]] = r
    return [cache[ex["id"]] for ex in examples], prompt_tokens
