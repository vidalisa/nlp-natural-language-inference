"""
Stage `data`: build every dataset once and save it in data/.

- SNLI: exactly the same 50,000 training pairs, 2,000 pilot pairs and cross-validation folds
  as in Projects 1 and 2 (same seed-0 code, same course `cross_validation_split`).
- SNLI test: a shuffled copy of the official test split (in-domain reference for Q4).
- MNLI matched / mismatched validation: out-of-domain test (Q4, domain shift).
- HANS: stress test for the overlap heuristics (Q4).

Every example is a dict: {"id", "premise", "hypothesis", "label", ...extra fields}.
"""
import os
import random
import pickle
import itertools
import urllib.request

import numpy as np

HANS_URL = "https://raw.githubusercontent.com/tommccoy1/hans/master/heuristics_evaluation_set.txt"


def cross_validation_split(pairs, k, seed=0):
    """
    Copy of part1.experiment.cross_validation_split from the course code (same shuffling),
    so seed 0/1/2 give exactly the folds of Projects 1 and 2. We only keep the ids.
    """
    random.seed(seed)
    pairs = list(pairs)
    ids = list(range(len(pairs)))
    random.shuffle(ids)
    ids_parts = np.array_split(np.array(ids, dtype=object), k)

    folds = {}
    for i in range(k):
        validation_ids = [int(j) for j in ids_parts[i]]
        training_ids = []
        for part_number, part in enumerate(ids_parts):
            if part_number != i:
                for j in part:
                    training_ids.append(int(j))
        folds[i] = {"training_ids": training_ids, "validation_ids": validation_ids}
    return folds


def snli_to_examples(split, prefix):
    """SNLI/MNLI split -> list of example dicts, without the pairs that have no agreed label (-1)."""
    premises = list(split["premise"])
    hypotheses = list(split["hypothesis"])
    labels = list(split["label"])
    genres = list(split["genre"]) if "genre" in split.column_names else None
    examples = []
    for i in range(len(labels)):
        if labels[i] == -1:
            continue
        example = {
            "id": f"{prefix}-{i}",
            "premise": premises[i],
            "hypothesis": hypotheses[i],
            "label": int(labels[i]),
        }
        if genres is not None:
            example["genre"] = genres[i]
        examples.append(example)
    return examples


def build_snli(cfg):
    from datasets import load_dataset
    d = cfg["data"]
    snli = load_dataset("stanfordnlp/snli")

    # --- same code as Project 1: one generator, first the train permutation, then the validation one
    all_train = snli_to_examples(snli["train"], "snli-train")
    all_val = snli_to_examples(snli["validation"], "snli-val")
    rng = np.random.default_rng(d["data_seed"])
    train_order = rng.permutation(len(all_train))
    train = []
    for i in train_order[: d["n_train"]]:
        train.append(all_train[i])
    val_order = rng.permutation(len(all_val))
    pilot = []
    for i in val_order[: d["n_pilot"]]:
        pilot.append(all_val[i])

    # --- folds: one 5-fold split per seed
    pairs_for_split = []
    for ex in train:
        pairs_for_split.append(((ex["premise"], ex["hypothesis"]), ex["label"]))
    folds = {}
    for seed in d["cv_seeds"]:
        folds[seed] = cross_validation_split(pairs_for_split, k=d["num_folds"], seed=seed)

    # --- official test split, shuffled once (so taking the first N is a random sample)
    test = snli_to_examples(snli["test"], "snli-test")
    random.Random(0).shuffle(test)

    return {"train": train, "pilot": pilot, "folds": folds, "test": test}


def stratified_shuffle(examples, key, seed=0):
    """
    Shuffle so that every prefix of the list is (nearly) balanced over `key`:
    we interleave the groups. Then `examples[:N]` is a balanced random sample for any N.
    """
    groups = {}
    for ex in examples:
        groups.setdefault(ex[key], []).append(ex)
    rng = random.Random(seed)
    names = sorted(groups)
    for name in names:
        rng.shuffle(groups[name])
    mixed = []
    for position in range(max(len(g) for g in groups.values())):
        round_items = []
        for name in names:
            if position < len(groups[name]):
                round_items.append(groups[name][position])
        rng.shuffle(round_items)
        mixed.extend(round_items)
    return mixed


def build_mnli():
    from datasets import load_dataset
    mnli = load_dataset("nyu-mll/multi_nli")
    out = {}
    for split, name in [("validation_matched", "mnli_matched"), ("validation_mismatched", "mnli_mismatched")]:
        examples = snli_to_examples(mnli[split], name)
        # balanced over genres, so a small sample still covers every genre
        out[name] = stratified_shuffle(examples, "genre", seed=0)
    return out


def clean_hans_sentence(s):
    # HANS sentences are tokenised ("The doctor danced ."); glue the punctuation back on
    for p in [" .", " ,", " ?", " !"]:
        s = s.replace(p, p.strip())
    return s


def build_hans(data_dir):
    path = os.path.join(data_dir, "hans_raw.txt")
    if not os.path.exists(path):
        print("downloading HANS from GitHub ...")
        urllib.request.urlretrieve(HANS_URL, path)
    examples = []
    with open(path) as f:
        header = f.readline().rstrip("\n").split("\t")
        for line in f:
            values = line.rstrip("\n").split("\t")
            row = dict(zip(header, values))
            examples.append({
                "id": "hans-" + row["pairID"],
                "premise": clean_hans_sentence(row["sentence1"]),
                "hypothesis": clean_hans_sentence(row["sentence2"]),
                # HANS is binary: 0 = entailment, 1 = non-entailment (neutral or contradiction)
                "label": 0 if row["gold_label"] == "entailment" else 1,
                "heuristic": row["heuristic"],
                "subcase": row["subcase"],
                "cell": row["heuristic"] + "/" + row["gold_label"],
            })
    # balanced over the 6 cells (3 heuristics x entailment/non-entailment)
    return stratified_shuffle(examples, "cell", seed=0)


def run_data(cfg):
    data_dir = cfg["paths"]["data_dir"]
    out_path = os.path.join(data_dir, "datasets.pkl")
    if os.path.exists(out_path):
        print(f"{out_path} already exists, nothing to do (delete it to rebuild)")
        return
    data = build_snli(cfg)
    data.update(build_mnli())
    data["hans"] = build_hans(data_dir)
    with open(out_path, "wb") as f:
        pickle.dump(data, f)

    print("SNLI train sample:", len(data["train"]), "| pilot:", len(data["pilot"]), "| test:", len(data["test"]))
    for seed in data["folds"]:
        sizes = [len(data["folds"][seed][k]["validation_ids"]) for k in data["folds"][seed]]
        print(f"  folds seed {seed}: validation sizes {sizes}")
    print("MNLI matched:", len(data["mnli_matched"]), "| mismatched:", len(data["mnli_mismatched"]))
    print("HANS:", len(data["hans"]))
    print("first training pair (should match Project 1):", data["train"][0])


def load_data(cfg):
    path = os.path.join(cfg["paths"]["data_dir"], "datasets.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError("Run the `data` stage first: python run.py --config ... --stage data")
    with open(path, "rb") as f:
        return pickle.load(f)


def fold_sets(data, seed, fold):
    """Training and validation examples of one fold."""
    train = data["train"]
    f = data["folds"][seed][fold]
    training = [train[i] for i in f["training_ids"]]
    validation = [train[i] for i in f["validation_ids"]]
    return training, validation
