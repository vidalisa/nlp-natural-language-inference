"""
Stage `baselines`: the best systems of Projects 1 and 2, retrained on the same folds and run on the
same evaluation sets as the LLMs (Q3: comparison with earlier projects; Q4: do they survive domain shift,
paraphrases and HANS?).

  p1-a1-r3   Project 1: BPE (vocab 1000, trained on all SNLI training text) + R3 features
             (bag-of-words of P and H, new tokens in H, overlap, length difference, negation)
             + log-linear model (course loglin: sklearn LogisticRegression, saga, max_iter 100)
  p2-bilstm  Project 2: frozen fastText wiki-news 300d, BiLSTM (hidden 100) + max-pooling,
             [u; v; |u-v|; u*v] -> MLP (2 x 256, dropout 0.5), Adam lr 1e-3, batch 64, gradient clipping 5,
             early stopping on the 2,000 pilot pairs (max 6 epochs, patience 2)

The code is copied from our Project 1 and Project 2 notebooks (same settings), only reorganised.
Results go into results/<profile>/final/ in the same format as the LLM systems, so analysis.ipynb
treats them like any other system.

One difference on purpose: the BiLSTM's vocabulary also contains the words of MNLI / HANS / the paraphrases.
The embeddings are frozen, so this doesn't change the trained model; it only means an unseen word gets its
fastText vector instead of <unk>, which is the fair way to test a pretrained-embedding model out of domain.
"""
import os
import io
import re
import copy
import time
import random
import zipfile
import urllib.request

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence

from .common import Tracker, append_row, done_ids, save_jsonl, gpu_name
from .data import load_data, fold_sets
from .predict import metrics

FASTTEXT_URL = "https://dl.fbaipublicfiles.com/fasttext/vectors-english/wiki-news-300d-1M.vec.zip"


# ================================================================ Project 1: A1_R3

def train_bpe(corpus, vocab_size=1000, min_frequency=2):
    """Same as part1.experiment.train_tokenizer (BPE with a Metaspace pre-tokenizer)."""
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.trainers import BpeTrainer
    from tokenizers.pre_tokenizers import Metaspace
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Metaspace()
    trainer = BpeTrainer(vocab_size=vocab_size, min_frequency=min_frequency, special_tokens=["[UNK]"])
    tokenizer.train_from_iterator(corpus, trainer=trainer)
    return tokenizer


def snli_training_text():
    """All SNLI training text, every premise once (Project 1, section 2)."""
    from datasets import load_dataset
    snli = load_dataset("stanfordnlp/snli")
    corpus, seen = [], set()
    for premise in snli["train"]["premise"]:
        if premise not in seen:
            seen.add(premise)
            corpus.append(premise)
    for hypothesis in snli["train"]["hypothesis"]:
        corpus.append(hypothesis)
    return corpus


NEGATION = re.compile(r"\b(?:not|no|never|nobody|nothing|none|cannot)\b|n't", re.IGNORECASE)


def has_negation(sentence):
    return NEGATION.search(sentence) is not None


class PairCrossFeatures:
    """R3 from Project 1 (copied)."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.vocab_size = tokenizer.get_vocab_size()

    def __len__(self):
        return self.vocab_size * 3 + 3

    def __call__(self, premise, hypothesis):
        premise_ids = self.tokenizer.encode(premise).ids
        hypothesis_ids = self.tokenizer.encode(hypothesis).ids
        premise_vector = np.zeros(self.vocab_size)
        for i in premise_ids:
            premise_vector[i] += 1
        hypothesis_vector = np.zeros(self.vocab_size)
        for i in hypothesis_ids:
            hypothesis_vector[i] += 1
        new_vector = np.zeros(self.vocab_size)
        for i in hypothesis_ids:
            if i not in premise_ids:
                new_vector[i] = 1
        if len(hypothesis_ids) > 0:
            overlap = sum(1 for i in hypothesis_ids if i in premise_ids) / len(hypothesis_ids)
        else:
            overlap = 0
        total_length = len(hypothesis_ids) + len(premise_ids)
        length_difference = (len(hypothesis_ids) - len(premise_ids)) / total_length if total_length > 0 else 0
        negation = 1 if (has_negation(hypothesis) and not has_negation(premise)) else 0
        return np.concatenate([premise_vector, hypothesis_vector, new_vector, [overlap, length_difference, negation]])


def r3_matrix(encoder, examples):
    """Sparse feature matrix, built in chunks (the same numbers as the course's csr_matrix(list of vectors))."""
    from scipy.sparse import csr_matrix, vstack
    parts = []
    for start in range(0, len(examples), 2000):
        rows = [encoder(ex["premise"], ex["hypothesis"]) for ex in examples[start:start + 2000]]
        parts.append(csr_matrix(np.array(rows)))
    return vstack(parts).tocsr()


class A1R3:
    name = "p1-a1-r3"

    def __init__(self, tokenizer):
        self.encoder = PairCrossFeatures(tokenizer)

    def fit(self, training, pilot, seed):
        from sklearn.linear_model import LogisticRegression
        # same as part1.loglin.fit (we add random_state so reruns give the same model)
        self.model = LogisticRegression(solver="saga", max_iter=100, n_jobs=-1, random_state=seed)
        self.model.fit(r3_matrix(self.encoder, training), [ex["label"] for ex in training])

    def predict_probs(self, examples):
        return self.model.predict_proba(r3_matrix(self.encoder, examples))


# ================================================================ Project 2: BiLSTM

PAD, UNK = 0, 1
BILSTM = {"hidden": 100, "lr": 1e-3, "batch_size": 64, "max_epochs": 6, "patience": 2, "max_len": 50}


def fasttext_tokenize(sentence):
    from nltk.tokenize import NLTKWordTokenizer
    return NLTKWordTokenizer().tokenize(sentence)     # cased, as chosen for fastText in Project 2


def load_fasttext(path, needed):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        print("downloading fastText wiki-news-300d-1M (~1 GB) ...")
        urllib.request.urlretrieve(FASTTEXT_URL, path)
    zf = zipfile.ZipFile(path)
    f = io.TextIOWrapper(zf.open(zf.namelist()[0]), encoding="utf-8", errors="replace")
    next(f)                                            # header line
    vectors = {}
    for line in f:
        parts = line.rstrip().rsplit(" ", 300)
        if parts[0] in needed:
            vectors[parts[0]] = np.array(parts[1:], dtype=np.float32)
    f.close()
    return vectors


class RNNEncoder(nn.Module):
    """Copied from Project 2 (BiLSTM + max-pooling over the outputs)."""

    def __init__(self, matrix, hidden):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(matrix.clone(), freeze=True, padding_idx=PAD)
        self.rnn = nn.LSTM(matrix.shape[1], hidden, batch_first=True, bidirectional=True)
        self.out_dim = 2 * hidden

    def forward(self, ids):
        lengths = (ids != PAD).sum(dim=1)
        packed = pack_padded_sequence(self.embedding(ids), lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=ids.shape[1])
        out = out.masked_fill(~(ids != PAD).unsqueeze(-1), -1e9)
        return out.max(dim=1).values


class RNNClassifier(nn.Module):
    def __init__(self, matrix, hidden):
        super().__init__()
        self.encoder = RNNEncoder(matrix, hidden)
        d = self.encoder.out_dim * 4
        self.mlp = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.5),
                                 nn.Linear(256, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, 3))

    def forward(self, p_ids, h_ids):
        u = self.encoder(p_ids)
        v = self.encoder(h_ids)
        return self.mlp(torch.cat([u, v, torch.abs(u - v), u * v], dim=1))


def pad(id_lists):
    return pad_sequence([torch.tensor(ids, dtype=torch.long) for ids in id_lists], batch_first=True, padding_value=PAD)


class BiLSTM:
    name = "p2-bilstm"

    def __init__(self, vocab, matrix, device, max_epochs):
        self.vocab, self.matrix, self.device = vocab, matrix, device
        self.max_epochs = max_epochs

    def ids(self, sentence):
        out = [self.vocab.get(t, UNK) for t in fasttext_tokenize(sentence)][: BILSTM["max_len"]]
        return out if out else [UNK]

    def _batches(self, examples, batch_size):
        for start in range(0, len(examples), batch_size):
            batch = examples[start:start + batch_size]
            p = pad([self.ids(ex["premise"]) for ex in batch]).to(self.device)
            h = pad([self.ids(ex["hypothesis"]) for ex in batch]).to(self.device)
            y = torch.tensor([ex["label"] for ex in batch]).to(self.device)
            yield p, h, y

    def _pilot_loss(self, model, pilot):
        model.eval()
        loss_fn = nn.CrossEntropyLoss(reduction="sum")
        total = 0.0
        with torch.no_grad():
            for p, h, y in self._batches(pilot, 512):
                total += loss_fn(model(p, h), y).item()
        return total / len(pilot)

    def fit(self, training, pilot, seed):
        torch.manual_seed(seed)
        random.seed(seed)
        model = RNNClassifier(self.matrix, BILSTM["hidden"]).to(self.device)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(params, lr=BILSTM["lr"])
        loss_fn = nn.CrossEntropyLoss()
        training = list(training)
        best_loss, best_state, bad = float("inf"), None, 0
        for epoch in range(1, self.max_epochs + 1):
            model.train()
            random.shuffle(training)
            for p, h, y in self._batches(training, BILSTM["batch_size"]):
                loss = loss_fn(model(p, h), y)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 5.0)
                optimizer.step()
            pilot_loss = self._pilot_loss(model, pilot)
            print(f"    epoch {epoch}: pilot loss {pilot_loss:.3f}")
            if pilot_loss < best_loss:
                best_loss, best_state, bad = pilot_loss, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= BILSTM["patience"]:
                    break
        model.load_state_dict(best_state)
        self.model = model

    def predict_probs(self, examples):
        self.model.eval()
        out = []
        with torch.no_grad():
            for p, h, _ in self._batches(examples, 512):
                out.append(torch.softmax(self.model(p, h), dim=-1).cpu().numpy())
        return np.concatenate(out)


def build_bilstm(cfg, data, robust, device):
    """Vocabulary = every word in our data that fastText knows (see the note at the top)."""
    needed = set()
    all_examples = list(data["train"]) + list(data["pilot"])
    for examples in robust.values():
        all_examples += list(examples)
    for ex in all_examples:
        needed.update(fasttext_tokenize(ex["premise"]))
        needed.update(fasttext_tokenize(ex["hypothesis"]))
    vectors = load_fasttext(cfg["baselines"]["fasttext_path"], needed)
    vocab = {"<pad>": PAD, "<unk>": UNK}
    rows = [np.zeros(300, dtype=np.float32), np.zeros(300, dtype=np.float32)]
    for word in sorted(vectors):
        vocab[word] = len(vocab)
        rows.append(vectors[word])
    print(f"fastText: {len(vectors):,} of {len(needed):,} word types found")
    return BiLSTM(vocab, torch.tensor(np.array(rows)), device, cfg["baselines"]["bilstm_max_epochs"])


# ================================================================ the stage

def run_baselines(cfg, device):
    from .experiments import robustness_sets
    bcfg, fcfg = cfg["baselines"], cfg["final"]
    data = load_data(cfg)
    robust = robustness_sets(cfg, data)
    out_dir = os.path.join(cfg["paths"]["results_dir"], "final")
    csv_path = os.path.join(out_dir, "final.csv")
    os.makedirs(out_dir, exist_ok=True)
    # the LSTM's packed sequences are not reliable on Apple's GPU: use CUDA or the CPU
    torch_device = "cuda" if device == "cuda" else "cpu"

    for system_name in bcfg["systems"]:
        cv_seeds = bcfg["cv_seeds"][system_name]
        todo_any = False
        for seed in cv_seeds:
            for fold in fcfg["folds"]:
                names = ["snli_cv"] + (list(robust) if seed == fcfg["robustness_seed"] else [])
                if any(f"{system_name}|{e}|{seed}|{fold}" not in done_ids(csv_path) for e in names):
                    todo_any = True
        if not todo_any:
            print(f"{system_name}: all runs done")
            continue

        print(f"\n=== baseline {system_name}")
        if system_name == "p1-a1-r3":
            print("training the BPE tokenizer on all SNLI training text ...")
            system = A1R3(train_bpe(snli_training_text()))
        elif system_name == "p2-bilstm":
            system = build_bilstm(cfg, data, robust, torch_device)
        else:
            raise ValueError(system_name)

        for seed in cv_seeds:
            for fold in fcfg["folds"]:
                eval_names = ["snli_cv"] + (list(robust) if seed == fcfg["robustness_seed"] else [])
                todo = [e for e in eval_names if f"{system_name}|{e}|{seed}|{fold}" not in done_ids(csv_path)]
                if not todo:
                    continue
                training, validation = fold_sets(data, seed, fold)
                if bcfg.get("train_size"):
                    training = training[: bcfg["train_size"]]
                if fcfg.get("max_cv"):
                    validation = validation[: fcfg["max_cv"]]
                print(f"training seed {seed} fold {fold} on {len(training):,} pairs")
                with Tracker() as train_tracker:
                    system.fit(training, data["pilot"], seed)
                sets = {"snli_cv": validation, **robust}
                for eval_name in todo:
                    examples = sets[eval_name]
                    with Tracker() as t:
                        probs = system.predict_probs(examples)
                    rows = []
                    for ex, p in zip(examples, probs):
                        row = {"id": ex["id"], "label": ex["label"], "pred": int(np.argmax(p)),
                               "probs": [round(float(x), 5) for x in p]}
                        for key in ["genre", "heuristic", "subcase", "cell", "variant", "pair_id"]:
                            if key in ex:
                                row[key] = ex[key]
                        rows.append(row)
                    m = metrics(rows, binary=(eval_name == "hans"))
                    save_jsonl(os.path.join(out_dir, "predictions", system_name, eval_name, f"s{seed}_f{fold}.jsonl"), rows)
                    append_row(csv_path, {
                        "run_id": f"{system_name}|{eval_name}|{seed}|{fold}", "system": system_name,
                        "model": system_name, "eval_set": eval_name, "seed": seed, "fold": fold,
                        "setting": "baseline", "lora": "", **m, "seconds": t.seconds,
                        "peak_memory_gb": t.peak_memory_gb, "prompt_tokens": -1, "gpu": gpu_name(),
                        "train_seconds": train_tracker.seconds, "train_peak_memory_gb": train_tracker.peak_memory_gb,
                    })
                    print(f"  seed {seed} fold {fold} {eval_name:16s} acc {m['accuracy']:.3f} ({t.seconds:.0f}s)")
