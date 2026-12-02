"""Naive Bayes on newsgroup posts: how separable are two topics, and which words decide it?

Upgrades on the course version:
- TF-IDF and Naive Bayes sit in one pipeline, tuned together by cross-validation.
- Headers, footers and quoted replies are removed so the model cannot cheat by
  reading the newsgroup name or an email signature.
- A linear SVM is run on the same features as a point of comparison.
- The topic pair is a parameter, so a hard pair can be tried next to an easy one.

Run: python -m projects.p07_email_similarity.email_nb
"""

from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from mlf.common import RANDOM_STATE, print_header

PAIRS = {
    "easy": ("comp.sys.ibm.pc.hardware", "rec.sport.hockey"),
    "hard": ("comp.sys.ibm.pc.hardware", "comp.sys.mac.hardware"),
}


def run_pair(categories: tuple[str, str], train=None, test=None) -> dict:
    kwargs = dict(
        categories=list(categories),
        remove=("headers", "footers", "quotes"),
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    if train is None:
        train = fetch_20newsgroups(subset="train", **kwargs)
    if test is None:
        test = fetch_20newsgroups(subset="test", **kwargs)

    nb = GridSearchCV(
        Pipeline(
            [("tfidf", TfidfVectorizer(stop_words="english", sublinear_tf=True)), ("clf", MultinomialNB())]
        ),
        {
            "tfidf__ngram_range": [(1, 1), (1, 2)],
            "tfidf__min_df": [1, 2],
            "clf__alpha": [0.01, 0.1, 0.5, 1.0],
        },
        scoring="f1_macro",
        cv=5,
        n_jobs=-1,
    ).fit(train.data, train.target)

    # same tuned TF-IDF settings, different classifier
    svm = clone(nb.best_estimator_).set_params(clf=LinearSVC()).fit(train.data, train.target)

    nb_f1 = f1_score(test.target, nb.predict(test.data), average="macro")
    svm_f1 = f1_score(test.target, svm.predict(test.data), average="macro")
    print(f"{categories[0]} vs {categories[1]}")
    print(f"  best NB settings: {nb.best_params_}")
    print(f"  test macro-F1 | Naive Bayes {nb_f1:.3f} | linear SVM {svm_f1:.3f}")

    vec, clf = nb.best_estimator_.named_steps["tfidf"], nb.best_estimator_.named_steps["clf"]
    words = np.asarray(vec.get_feature_names_out())
    # log-probability ratio: words far more likely under one class than the other
    ratio = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    for cls, idx in [
        (train.target_names[1], np.argsort(ratio)[-8:][::-1]),
        (train.target_names[0], np.argsort(ratio)[:8]),
    ]:
        print(f"  most telling words for {cls}: {', '.join(words[idx])}")
    return {"nb_f1": nb_f1, "svm_f1": svm_f1}


def main() -> dict:
    results = {}
    for label, pair in PAIRS.items():
        print_header(f"{label} pair")
        results[label] = run_pair(pair)
    return results


if __name__ == "__main__":
    main()
