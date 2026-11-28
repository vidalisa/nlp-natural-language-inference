"""
One entry point for every experiment of Project 3.

    python run.py --config configs/small.yaml --stage data        # laptop
    python run.py --config configs/small.yaml --stage all
    sbatch jobs/run.sh full prompting                              # Snellius, same code

Stages, in order: data -> prompting -> finetune -> paraphrase -> final -> baselines   ("all" runs them in this order)
(baselines only needs data and paraphrase, so it can also run right after those)

Options:
    --models qwen-0.5b-instruct     only run these models (useful to split Snellius jobs)
    --set final.max_cv=500          change a config value from the command line
"""
import argparse

import yaml

from p3.common import load_config, get_device, gpu_name

STAGES = ["data", "prompting", "finetune", "paraphrase", "final", "baselines"]


def apply_override(cfg, text):
    """--set a.b.c=value  (value is read as YAML, so numbers, lists and null work)"""
    key, value = text.split("=", 1)
    parts = key.split(".")
    target = cfg
    for part in parts[:-1]:
        target = target[part]
    target[parts[-1]] = yaml.safe_load(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", required=True, choices=STAGES + ["all"])
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--set", nargs="+", default=[], dest="overrides")
    args = parser.parse_args()

    cfg = load_config(args.config)
    for text in args.overrides:
        apply_override(cfg, text)
    device = get_device()
    print(f"profile: {cfg['profile']} | device: {device} ({gpu_name()}) | results in {cfg['paths']['results_dir']}")

    stages = STAGES if args.stage == "all" else [args.stage]
    for stage in stages:
        print(f"\n################ stage: {stage}")
        if stage == "data":
            from p3.data import run_data
            run_data(cfg)
        elif stage == "prompting":
            from p3.experiments import run_prompting
            run_prompting(cfg, device, args.models)
        elif stage == "finetune":
            from p3.experiments import run_finetune
            run_finetune(cfg, device, args.models)
        elif stage == "paraphrase":
            from p3.data import load_data
            from p3.paraphrase import run_paraphrase
            run_paraphrase(cfg, load_data(cfg), device)
        elif stage == "final":
            from p3.experiments import run_final
            run_final(cfg, device, args.models)
        elif stage == "baselines":
            from p3.baselines import run_baselines
            run_baselines(cfg, device)


if __name__ == "__main__":
    main()
