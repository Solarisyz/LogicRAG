import re
import string
from collections import Counter

ARTICLES = re.compile(r"\b(a|an|the)\b")
PUNCTUATION = str.maketrans("", "", string.punctuation)
SPECIAL_ANSWERS = {"yes", "no", "noanswer"}


def normalize_answer(answer: str) -> str:
    return " ".join(ARTICLES.sub(" ", answer.lower().translate(PUNCTUATION)).split())


def answer_scores(answer: str, gold_answer: str) -> dict[str, float]:
    predicted, gold = normalize_answer(answer), normalize_answer(gold_answer)
    exact = float(predicted == gold)
    overlap = sum((Counter(predicted.split()) & Counter(gold.split())).values())
    if not overlap or (not exact and (predicted in SPECIAL_ANSWERS or gold in SPECIAL_ANSWERS)):
        return {"em": exact, "f1": 0.0}
    f1 = 2 * overlap / (len(predicted.split()) + len(gold.split()))
    return {"em": exact, "f1": f1}
