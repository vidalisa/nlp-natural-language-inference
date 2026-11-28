"""
Stage `paraphrase` (Q4: robustness to paraphrastic variation).

We take a balanced sample of the SNLI *test* split (never used for training or for choosing settings),
paraphrase the premise and the hypothesis separately, and build three variants per pair:
    P'+H   (premise paraphrased)
    P+H'   (hypothesis paraphrased)
    P'+H'  (both)
plus the original P+H, so we can measure consistency and accuracy under each kind of change.

Paraphrasers:
  - "dipper":  DIPPER (11B T5, the course's paraphraser). Needs a big GPU -> Snellius only.
  - "t5-base": a small T5 paraphraser (humarin/chatgpt_paraphraser_on_T5_base). Runs on a laptop,
               so we can test the pipeline today, and on Snellius it gives a second paraphraser to compare.

Quality checks (we need them: in NLI a small change, e.g. dropping "not" or "some", can flip the label):
  - how much the wording changed (word overlap), and how often the paraphrase is identical
  - semantic similarity with a sentence-embedding model (if sentence-transformers is installed)
  - a CSV with 50 random paraphrases to annotate by hand (meaning kept? label kept?)
"""
import os
import re
import csv
import random
import time

import torch

from .common import save_json, load_jsonl, save_jsonl


class DipperParaphraser:
    """Copied from the course's utils/paraphrase.py (originally from the DIPPER authors), device made configurable."""

    def __init__(self, device, model="kalpeshk2011/dipper-paraphraser-xxl"):
        from transformers import T5Tokenizer, T5ForConditionalGeneration
        start = time.time()
        self.device = device
        self.tokenizer = T5Tokenizer.from_pretrained("google/t5-v1_1-xxl")
        from .common import dtype_kwargs
        self.model = T5ForConditionalGeneration.from_pretrained(model, **dtype_kwargs(torch.float16))
        self.model.to(device)
        self.model.eval()
        print(f"{model} loaded in {time.time() - start:.0f}s")

    def paraphrase(self, text, lex_diversity=40, order_diversity=20, **kwargs):
        from nltk.tokenize import sent_tokenize
        lex_code = int(100 - lex_diversity)
        order_code = int(100 - order_diversity)
        sentences = sent_tokenize(" ".join(text.split()))
        prefix, output = "", ""
        for i in range(0, len(sentences), 3):
            window = " ".join(sentences[i:i + 3])
            model_input = f"lexical = {lex_code}, order = {order_code}"
            if prefix:
                model_input += f" {prefix}"
            model_input += f" <sent> {window} </sent>"
            encoded = self.tokenizer([model_input], return_tensors="pt").to(self.device)
            with torch.inference_mode():
                out = self.model.generate(**encoded, **kwargs)
            out = self.tokenizer.batch_decode(out, skip_special_tokens=True)[0]
            prefix += " " + out
            output += " " + out
        return output.strip()


class T5Paraphraser:
    def __init__(self, device, model="humarin/chatgpt_paraphraser_on_T5_base"):
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model).to(device)
        self.model.eval()

    def paraphrase(self, text, **kwargs):
        encoded = self.tokenizer(["paraphrase: " + text], return_tensors="pt").to(self.device)
        with torch.inference_mode():
            out = self.model.generate(**encoded, max_new_tokens=64, do_sample=True,
                                      top_p=kwargs.get("top_p", 0.9))
        return self.tokenizer.decode(out[0], skip_special_tokens=True).strip()


def words(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def word_change(original, paraphrase):
    """1 - Jaccard overlap of the word sets: 0 = same words, 1 = no word in common."""
    a, b = set(words(original)), set(words(paraphrase))
    if len(a | b) == 0:
        return 0.0
    return 1 - len(a & b) / len(a | b)


NEGATIONS = {"not", "no", "never", "nobody", "nothing", "none", "n't", "cannot"}


def negation_changed(original, paraphrase):
    """Did a negation word appear or disappear? (a cheap flag for label-changing paraphrases)"""
    def has_neg(t):
        return any(w in NEGATIONS or w.endswith("n't") for w in words(t))
    return has_neg(original) != has_neg(paraphrase)


def run_paraphrase(cfg, data, device):
    pcfg = cfg["paraphrase"]
    out_dir = os.path.join(cfg["paths"]["results_dir"], "paraphrases", pcfg["model"])
    out_path = os.path.join(out_dir, "paraphrases.jsonl")
    if os.path.exists(out_path):
        print(f"{out_path} exists, skipping (delete it to redo)")
        return

    # balanced sample of the SNLI test split
    rng = random.Random(pcfg["seed"])
    sample = []
    for label in [0, 1, 2]:
        of_label = [ex for ex in data["test"] if ex["label"] == label]
        sample += rng.sample(of_label, pcfg["n_per_class"])

    if pcfg["model"] == "dipper":
        if device != "cuda":
            print("DIPPER needs a large GPU; skipping. (Use paraphrase.model: t5-base for laptop tests.)")
            return
        import nltk
        nltk.download("punkt", quiet=True)
        nltk.download("punkt_tab", quiet=True)
        paraphraser = DipperParaphraser(device)
        gen_kwargs = dict(lex_diversity=pcfg["lex_diversity"], order_diversity=pcfg["order_diversity"],
                          do_sample=True, top_p=pcfg["top_p"], max_length=128)
    else:
        paraphraser = T5Paraphraser(device, model=pcfg.get("t5_model", "humarin/chatgpt_paraphraser_on_T5_base"))
        gen_kwargs = dict(top_p=pcfg["top_p"])

    torch.manual_seed(pcfg["seed"])
    rows = []
    start = time.time()
    for i, ex in enumerate(sample):
        new_p = paraphraser.paraphrase(ex["premise"], **gen_kwargs)
        new_h = paraphraser.paraphrase(ex["hypothesis"], **gen_kwargs)
        rows.append({"id": ex["id"], "label": ex["label"], "premise": ex["premise"], "hypothesis": ex["hypothesis"],
                     "premise_para": new_p, "hypothesis_para": new_h})
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(sample)} paraphrased ({time.time() - start:.0f}s)")
    seconds = time.time() - start
    save_jsonl(out_path, rows)
    quality_report(rows, out_dir, seconds, pcfg)


def quality_report(rows, out_dir, seconds, pcfg):
    stats = {"model": pcfg["model"], "n_pairs": len(rows), "seconds": seconds}
    for part in ["premise", "hypothesis"]:
        changes = [word_change(r[part], r[part + "_para"]) for r in rows]
        stats[f"{part}_mean_word_change"] = sum(changes) / len(changes)
        stats[f"{part}_identical"] = sum(r[part].strip().lower() == r[part + "_para"].strip().lower() for r in rows) / len(rows)
        stats[f"{part}_negation_changed"] = sum(negation_changed(r[part], r[part + "_para"]) for r in rows) / len(rows)

    # semantic similarity, if the library is there (pip install sentence-transformers)
    try:
        from sentence_transformers import SentenceTransformer
        encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        for part in ["premise", "hypothesis"]:
            a = encoder.encode([r[part] for r in rows], convert_to_tensor=True, normalize_embeddings=True)
            b = encoder.encode([r[part + "_para"] for r in rows], convert_to_tensor=True, normalize_embeddings=True)
            sims = (a * b).sum(-1).cpu().tolist()
            stats[f"{part}_mean_cosine"] = sum(sims) / len(sims)
            for r, s in zip(rows, sims):
                r[part + "_cosine"] = round(s, 4)
        save_jsonl(os.path.join(out_dir, "paraphrases.jsonl"), rows)
    except ImportError:
        print("sentence-transformers not installed: skipping the similarity check")
    save_json(os.path.join(out_dir, "quality.json"), stats)
    print(stats)

    # 50 random paraphrases to check by hand
    rng = random.Random(0)
    picked = rng.sample(rows, min(25, len(rows)))
    with open(os.path.join(out_dir, "manual_check.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "part", "original", "paraphrase", "meaning_kept (1/0)", "label_kept (1/0)"])
        for r in picked:
            for part in ["premise", "hypothesis"]:
                writer.writerow([r["id"], part, r[part], r[part + "_para"], "", ""])


def paraphrase_variants(cfg):
    """The four versions of every sampled pair, ready for prediction (each example has a `variant`)."""
    path = os.path.join(cfg["paths"]["results_dir"], "paraphrases", cfg["paraphrase"]["model"], "paraphrases.jsonl")
    if not os.path.exists(path):
        return None
    examples = []
    for r in load_jsonl(path):
        for variant, p, h in [("original", r["premise"], r["hypothesis"]),
                              ("premise", r["premise_para"], r["hypothesis"]),
                              ("hypothesis", r["premise"], r["hypothesis_para"]),
                              ("both", r["premise_para"], r["hypothesis_para"])]:
            examples.append({"id": r["id"] + "|" + variant, "pair_id": r["id"], "variant": variant,
                             "premise": p, "hypothesis": h, "label": r["label"]})
    return examples
