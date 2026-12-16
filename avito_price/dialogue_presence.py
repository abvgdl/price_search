import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

from .candidates import PLACEHOLDER
from .price_classifier import price_labels

DIGITS = re.compile(r"\d+")


def dialogue_document(dialogue):
    lines = [f"VERTICAL_{dialogue.vertical}"]
    for message in dialogue.messages:
        role = "SELLER" if message.side else "BUYER"
        text = DIGITS.sub("0", PLACEHOLDER.sub(" ", message.text))
        lines.append(f"{role} {text}")
    return "\n".join(lines)


def fit_dialogue_presence(dialogues, config, seed):
    options = {"min_df": config["min_df"], "sublinear_tf": True}
    features = make_union(
        TfidfVectorizer(
            analyzer="word", ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b", **options
        ),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), **options),
    )
    model = make_pipeline(
        features,
        LogisticRegression(
            C=config["c"],
            solver="liblinear",
            max_iter=500,
            random_state=seed,
        ),
    )
    return model.fit(
        [dialogue_document(dialogue) for dialogue in dialogues], price_labels(dialogues)
    )


def dialogue_probabilities(model, dialogues):
    return model.predict_proba([dialogue_document(dialogue) for dialogue in dialogues])[:, 1]
