"""
How we turn an NLI pair into a prompt (Q1).

A "setting" is a dict that describes one prompting configuration, e.g.
    {"instruction": "basic", "k_shot": 3, "selection": "balanced", "draw_seed": 0,
     "order_seed": 0, "decoding": "score"}
"""
import re
import random

from .common import LABEL_NAMES

# ---------------------------------------------------------------- instructions (Q1: does the instruction matter?)

LETTERS = ["A", "B", "C"]

INSTRUCTIONS = {
    # the course instruction, rewritten for NLI
    "basic": (
        "You are a bot that decides how two sentences are related. "
        "The options are: (A) entailment, (B) neutral, (C) contradiction. "
        "Just respond with the letter of the option (A/B/C)."
    ),
    # adds a definition of every label
    "definitions": (
        "You are given a premise and a hypothesis. Decide how they are related:\n"
        "(A) entailment: if the premise is true, the hypothesis must also be true.\n"
        "(B) neutral: the premise neither proves nor rules out the hypothesis.\n"
        "(C) contradiction: if the premise is true, the hypothesis must be false.\n"
        "Just respond with the letter of the option (A/B/C)."
    ),
    # the question the SNLI/MNLI annotators were actually asked
    "question": (
        "Read the premise and the hypothesis. Given the premise, is the hypothesis "
        "(A) definitely true, (B) might be true, or (C) definitely false? "
        "Just respond with the letter of the option (A/B/C)."
    ),
    # same task, but the model answers with the label word instead of a letter
    "words": (
        "You are a bot that decides how two sentences are related. "
        "Respond with exactly one word: entailment, neutral or contradiction."
    ),
}


def answer_options(setting):
    """The strings the model should answer with, in label order (0, 1, 2)."""
    if setting["instruction"] == "words":
        return list(LABEL_NAMES)
    return list(LETTERS)


def format_pair(example):
    return f"Premise: {example['premise']}\nHypothesis: {example['hypothesis']}\nAnswer:"


def build_messages(example, setting, demos):
    """Chat messages for one example. Demonstrations go in the system message, like in the course code."""
    options = answer_options(setting)
    system = INSTRUCTIONS[setting["instruction"]]
    if len(demos) > 0:
        system += "\n\nHere are some examples of inputs and outputs:\n"
        for demo in demos:
            system += format_pair(demo) + " " + options[demo["label"]] + "\n\n"
        system = system.rstrip("\n")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": format_pair(example)},
    ]


def parse_answer(text, setting):
    """
    Generated text -> label id (0/1/2), or -1 if we can't find an option.
    (The course parser checks `"A" in text`, which also fires on words like "Answer";
    here we look for the option as a separate word.)
    """
    if setting["instruction"] == "words":
        text = text.lower()
        best, best_position = -1, len(text) + 1
        for label, word in enumerate(LABEL_NAMES):
            position = text.find(word[:6])   # also accepts "entails", "contradicts", ...
            if position != -1 and position < best_position:
                best, best_position = label, position
        return best
    match = re.search(r"\b([ABC])\b", text)
    if match is None:
        return -1
    return LETTERS.index(match.group(1))


# ---------------------------------------------------------------- demonstrations (Q1: number, choice, order)

class DemoSelector:
    """
    Picks the demonstrations from a fold's training set.

    selection:
      - "random":   k random training examples
      - "balanced": the same number of examples of every label
      - "similar":  for every label, the training examples most similar to the test pair (TF-IDF)
    draw_seed decides which examples are drawn, order_seed in which order they are shown.
    """

    def __init__(self, training):
        self.training = training
        self.by_label = {0: [], 1: [], 2: []}
        for ex in training:
            self.by_label[ex["label"]].append(ex)
        self.tfidf = None

    def _fit_tfidf(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        texts = [ex["premise"] + " " + ex["hypothesis"] for ex in self.training]
        self.tfidf = TfidfVectorizer(lowercase=True)
        self.matrix = self.tfidf.fit_transform(texts)
        self.labels = [ex["label"] for ex in self.training]

    def fixed_demos(self, setting):
        """Demos that are the same for every test example (random / balanced)."""
        k = setting["k_shot"]
        rng = random.Random(setting.get("draw_seed", 0))
        if k == 0:
            demos = []
        elif setting["selection"] == "random" or k < 3:
            demos = rng.sample(self.training, k)
        elif setting["selection"] == "balanced":
            demos = []
            for label in [0, 1, 2]:
                demos += rng.sample(self.by_label[label], k // 3)
            # if k is not a multiple of 3, top up with random examples
            demos += rng.sample(self.training, k - len(demos))
        else:
            raise ValueError(setting["selection"])
        return self._order(demos, setting)

    def similar_demos(self, examples, setting):
        """One list of demos per test example (selection = "similar")."""
        if self.tfidf is None:
            self._fit_tfidf()
        k = setting["k_shot"]
        per_label = max(1, k // 3)
        queries = self.tfidf.transform([ex["premise"] + " " + ex["hypothesis"] for ex in examples])
        all_demos = []
        # in chunks, so we never hold a (test x training) matrix for all examples at once
        for start in range(0, len(examples), 256):
            similarities = (queries[start:start + 256] @ self.matrix.T).toarray()
            for row in similarities:
                all_demos.append(self._pick_similar(row, k, per_label, setting))
        return all_demos

    def _pick_similar(self, row, k, per_label, setting):
        """The most similar training examples, `per_label` of every label."""
        ranked = row.argsort()[::-1]
        demos = []
        counts = {0: 0, 1: 0, 2: 0}
        for j in ranked:
            label = self.labels[j]
            if counts[label] < per_label:
                demos.append(self.training[j])
                counts[label] += 1
            if len(demos) == per_label * 3:
                break
        return self._order(demos[:k], setting)

    def _order(self, demos, setting):
        demos = list(demos)
        random.Random(1000 + setting.get("order_seed", 0)).shuffle(demos)
        return demos

    def demos_for(self, examples, setting):
        if setting["k_shot"] > 0 and setting["selection"] == "similar":
            return self.similar_demos(examples, setting)
        fixed = self.fixed_demos(setting)
        return [fixed for _ in examples]
