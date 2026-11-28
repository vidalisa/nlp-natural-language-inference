# NLP1 Project 3 – LLMs for NLI (SNLI)

Zero-/few-shot prompting, LoRA fine-tuning and robustness tests for Qwen2.5-0.5B-Instruct and
Llama-3.2-3B-Instruct on SNLI. The data, folds and ROPE are the same as in Projects 1 and 2.

**The same code runs on the laptop and on Snellius.** Only the config changes:

| | command | what it does |
|---|---|---|
| laptop | `python run.py --config configs/small.yaml --stage all` | tiny numbers, only checks that everything runs |
| Snellius | `sbatch jobs/run.sh full <stage>` | the real experiments |

## Folder layout

```
run.py                 single entry point: --config, --stage, --models, --set
configs/small.yaml     laptop test profile
configs/full.yaml      Snellius profile (all experiment choices live here)
jobs/run.sh            sbatch wrapper for any stage
p3/data.py             SNLI sample + folds (identical to Projects 1-2), SNLI test, MNLI, HANS
p3/prompts.py          instructions, demonstration selection, answer parsing
p3/predict.py          scoring / greedy / sampling decoders, metrics
p3/finetune.py         LoRA training loop
p3/paraphrase.py       DIPPER / T5 paraphrases + quality checks
p3/baselines.py        Project 1 (A1_R3) and Project 2 (BiLSTM) retrained on the same folds
p3/experiments.py      the stages (prompting, finetune, final)
analysis.ipynb         reads the results and makes every table/figure (runs on the laptop)
```

## Stages (run them in this order)

| stage | question | what it does | output |
|---|---|---|---|
| `data` | – | builds `data/datasets.pkl` (CPU only, a few minutes) | data/ |
| `prompting` | Q1 | instruction × answer format × decoder, number/choice/order of demonstrations, sampling parameters; all on the 2,000 pilot pairs | `results/<profile>/prompting/` |
| `finetune` | Q2 | LoRA sweep (rank, target layers, learning rate, epochs, training-set size) on fold 0, evaluated on the pilot pairs | `results/<profile>/finetune/` |
| `paraphrase` | Q4 | paraphrases premise and hypothesis of 300 SNLI test pairs (100 per label) | `results/<profile>/paraphrases/` |
| `final` | Q3, Q4 | picks the best zero-shot / few-shot / LoRA setting **from the pilot results**, runs it on the CV folds and on SNLI test, MNLI matched/mismatched, HANS and the paraphrases | `results/<profile>/final/` |
| `baselines` | Q3, Q4 | retrains Project 1's A1_R3 and Project 2's BiLSTM on the same folds and runs them on the same evaluation sets | `results/<profile>/final/` (same files, so they are just two more systems) |

Every stage writes one CSV row per finished run and **skips runs that are already done**, so a job that hits
its time limit can simply be resubmitted. Delete a row (or the file) to redo a run.

## Today: laptop test

```bash
pip install torch transformers peft datasets accelerate pyyaml scikit-learn pandas baycomp matplotlib nltk sentencepiece
pip install sentence-transformers      # optional: semantic similarity of paraphrases
python run.py --config configs/small.yaml --stage all
```

This downloads Qwen-0.5B (~1 GB), a small T5 paraphraser (~0.9 GB), SNLI, MNLI and HANS.
It runs on CPU or an Apple GPU. Then open `analysis.ipynb` and Run All to check that the tables and figures come out.
The numbers mean nothing (40 examples, 20 LoRA steps).

## Tomorrow: Snellius

```bash
# once
cd ~/nlp1/project3            # wherever you copy this folder
mkdir -p logs
huggingface-cli login         # Llama 3.2 is gated: accept the licence on its Hugging Face page first
# check the three paths at the top of jobs/run.sh (venv, HF cache, adapters folder)

python run.py --config configs/full.yaml --stage data          # on the login node, CPU only

sbatch jobs/run.sh full prompting --models qwen-0.5b-instruct
sbatch jobs/run.sh full prompting --models llama-3b-instruct
sbatch jobs/run.sh full finetune  --models qwen-0.5b-instruct
sbatch jobs/run.sh full finetune  --models llama-3b-instruct
sbatch jobs/run.sh full paraphrase
# after paraphrase (it uses the paraphrases):
sbatch jobs/run.sh full baselines
# when prompting and finetune are done:
sbatch --time=12:00:00 jobs/run.sh full final --models qwen-0.5b-instruct
sbatch --time=12:00:00 jobs/run.sh full final --models llama-3b-instruct
```

The first five jobs don't depend on each other, so they can run at the same time.
`final` reads the prompting and finetune results, so it must come after them.
Then copy `results/full/` to the laptop and run `analysis.ipynb`.

Useful: `--set final.max_cv=1000` (or any config value) changes a setting for one run without editing the file.

## Design choices (and why) – useful for the oral

- **Same data as Projects 1–2.** Same 50k SNLI sample, same 2k pilot pairs, same course `cross_validation_split`
  (seeds 0/1/2), same Bayesian correlated t-test with ROPE 0.01, so the comparison with Projects 1–2 is fair.
- **Choose on the pilot pairs, report on the folds.** All prompting and LoRA choices are made on the pilot pairs;
  the CV folds and robustness sets are only used to report the chosen systems (the same rule as in Project 1).
- **Scoring decoder by default.** Instead of generating text and parsing it, we read the probabilities of the
  answer tokens (A/B/C) at the first answer position. Every answer is valid, it needs one forward pass, and it gives
  probabilities we use for selective prediction (Q5). Greedy generation and sampling are compared in Q1.
- **Better answer parser.** The course parser checks `"A" in text`, which also matches "Answer". We look for the
  letter as a separate word. Invalid answers count as wrong, and their share is reported. There are no sampling retries,
  so the decoders are compared fairly.
- **LoRA loss only on the answer.** The course collator also trains on the prompt tokens. We mask them, so the loss
  is −log p(answer | prompt), the objective from the slides. We use a plain PyTorch loop instead of TRL, which works
  with any library version and logs time and memory directly.
- **Paraphrases of the SNLI test split.** These pairs are never trained on or used to choose settings. Premise and
  hypothesis are paraphrased separately (P'+H, P+H', P'+H'). Quality is checked automatically (word change, negation
  flips, similarity) and by hand (`manual_check.csv`).
- **HANS** is downloaded from the authors' GitHub and balanced over its 6 cells (3 heuristics × 2 labels).
  Our 3-class predictions are mapped to entailment vs non-entailment.
- **Llama's chat template** writes today's date into the prompt. We fix the date so prompts don't change from day to day.

- **Projects 1–2 baselines are retrained, not copied.** Their per-fold predictions were not saved, and Q4 needs
  them on MNLI / HANS / the paraphrases anyway. The code and settings are the ones from our notebooks
  (A1_R3: BPE 1000 on all SNLI training text + R3 + saga log-linear; BiLSTM: frozen fastText, max-pool, hidden 100,
  lr 1e-3, early stopping on the pilot pairs). The analysis prints the reproduced seed-0 means next to the recorded
  ones (0.6634 and 0.7523), as a check. The BiLSTM vocabulary also includes the words of the out-of-domain sets:
  the embeddings are frozen, so the model is the same; unseen words just get their fastText vector instead of `<unk>`.

## AI assistance

Code written with Claude (Anthropic), based on the course scripts `utils/generate.py`, `utils/fine_tuning.py`,
`utils/paraphrase.py` and `part1/analysis.py`; reviewed and run by the group.
