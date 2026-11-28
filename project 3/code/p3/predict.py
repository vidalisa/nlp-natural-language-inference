"""
Turning prompts into predictions (Q1: how do we frame classification as prompting?).

Three decoding options (setting["decoding"]):
  - "score":  one forward pass; we read the next-token probabilities of the three answer options
              (A/B/C, or the first token of entailment/neutral/contradiction) and take the largest.
              This is a constrained decoder: the answer is always one of the options, and we get
              a probability for every class (used again for selective prediction in Q5).
  - "greedy": generate a short answer with the greedy decoder and parse it (like the course code).
  - "sample": sample `n_samples` answers with temperature / top-p and take a majority vote.
"""
from collections import Counter

import torch

from .prompts import build_messages, answer_options, parse_answer

# Llama's chat template writes today's date into the prompt; we fix it so prompts never change
CHAT_KWARGS = {"date_string": "26 Jul 2024"}


class Predictor:
    def __init__(self, model, tokenizer, device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

    # ------------------------------------------------------------ prompts

    def prompt_string(self, example, setting, demos):
        messages = build_messages(example, setting, demos)
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **CHAT_KWARGS
        )

    def _encode(self, prompts):
        batch = self.tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors="pt")
        return batch["input_ids"].to(self.device), batch["attention_mask"].to(self.device)

    def option_token_ids(self, setting):
        ids = []
        for option in answer_options(setting):
            ids.append(self.tokenizer.encode(option, add_special_tokens=False)[0])
        assert len(set(ids)) == len(ids), f"answer options share their first token: {ids}"
        return ids

    # ------------------------------------------------------------ the three decoders

    @torch.inference_mode()
    def score_batch(self, prompts, option_ids):
        input_ids, attention_mask = self._encode(prompts)
        # positions count only real tokens, so left padding doesn't shift them
        position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0)
        logits = self.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids).logits
        last = logits[:, -1, :].float()                      # left padding: -1 is the last real token
        full_probs = torch.softmax(last, dim=-1)
        option_probs = full_probs[:, option_ids]
        mass = option_probs.sum(dim=-1)                       # how much probability went to the options at all
        option_probs = option_probs / mass.unsqueeze(-1)      # renormalise over the 3 options
        return option_probs.cpu().tolist(), mass.cpu().tolist(), int(input_ids.numel())

    @torch.inference_mode()
    def generate_batch(self, prompts, do_sample, temperature=1.0, top_p=1.0, n=1, max_new_tokens=10):
        input_ids, attention_mask = self._encode(prompts)
        kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=self.tokenizer.pad_token_id)
        if do_sample:
            kwargs.update(do_sample=True, temperature=temperature, top_p=top_p, num_return_sequences=n)
        else:
            kwargs.update(do_sample=False, num_beams=1)
            # silence warnings about sampling settings stored in the model's generation config
            kwargs.update(temperature=None, top_p=None, top_k=None)
        outputs = self.model.generate(input_ids, attention_mask=attention_mask, **kwargs)
        texts = self.tokenizer.batch_decode(outputs[:, input_ids.shape[1]:], skip_special_tokens=True)
        grouped = []
        for i in range(len(prompts)):
            grouped.append(texts[i * n:(i + 1) * n])
        return grouped, int(input_ids.numel())

    # ------------------------------------------------------------ main entry

    def predict(self, examples, setting, demos_per_example, batch_size=16, seed=0):
        """Returns one dict per example with the prediction (and probabilities when scoring)."""
        torch.manual_seed(seed)
        decoding = setting.get("decoding", "score")
        option_ids = self.option_token_ids(setting) if decoding == "score" else None
        rows = []
        prompt_tokens = 0
        for start in range(0, len(examples), batch_size):
            batch = examples[start:start + batch_size]
            demos = demos_per_example[start:start + batch_size]
            prompts = []
            for ex, d in zip(batch, demos):
                prompts.append(self.prompt_string(ex, setting, d))

            if decoding == "score":
                probs, mass, n_tokens = self.score_batch(prompts, option_ids)
                for ex, p, m in zip(batch, probs, mass):
                    rows.append(self._row(ex, pred=int(max(range(3), key=lambda c: p[c])),
                                          probs=[round(x, 5) for x in p], option_mass=round(m, 5)))
            elif decoding == "greedy":
                texts, n_tokens = self.generate_batch(prompts, do_sample=False)
                for ex, t in zip(batch, texts):
                    rows.append(self._row(ex, pred=parse_answer(t[0], setting), text=t[0]))
            elif decoding == "sample":
                n = setting.get("n_samples", 1)
                texts, n_tokens = self.generate_batch(prompts, do_sample=True, n=n,
                                                      temperature=setting["temperature"],
                                                      top_p=setting.get("top_p", 1.0))
                for ex, t in zip(batch, texts):
                    votes = [parse_answer(x, setting) for x in t]
                    rows.append(self._row(ex, pred=majority_vote(votes), text=t,
                                          agreement=agreement(votes)))
            else:
                raise ValueError(decoding)
            prompt_tokens += n_tokens
        return rows, prompt_tokens

    def _row(self, ex, **values):
        row = {"id": ex["id"], "label": ex["label"]}
        for key in ["genre", "heuristic", "subcase", "cell", "variant", "pair_id"]:
            if key in ex:
                row[key] = ex[key]
        row.update(values)
        return row


def majority_vote(votes):
    valid = [v for v in votes if v != -1]
    if len(valid) == 0:
        return -1
    return Counter(valid).most_common(1)[0][0]


def agreement(votes):
    """Share of samples that agree with the majority vote (a confidence signal for Q5)."""
    winner = majority_vote(votes)
    if winner == -1:
        return 0.0
    return sum(v == winner for v in votes) / len(votes)


# ---------------------------------------------------------------- metrics

def metrics(rows, binary=False):
    """Accuracy, macro-F1 and the share of invalid answers. binary=True for HANS (0 vs not-0)."""
    from sklearn.metrics import accuracy_score, f1_score
    gold, pred = [], []
    for r in rows:
        p = r["pred"]
        if binary and p != -1:
            p = 0 if p == 0 else 1          # neutral and contradiction both mean "non-entailment"
        gold.append(r["label"])
        pred.append(p)
    labels = [0, 1] if binary else [0, 1, 2]
    return {
        "accuracy": accuracy_score(gold, pred),
        "macro_f1": f1_score(gold, pred, labels=labels, average="macro", zero_division=0),
        "invalid_rate": sum(p == -1 for p in pred) / len(pred),
        "n": len(pred),
    }
