"""Score reviews with numpy only.

`export_*` turn the trained scikit-learn models into plain arrays (no pickle), and
`Scorer` reproduces their TF-IDF and linear layers. This keeps scikit-learn and the
pickled vocabularies (about 180 MB together) out of the 512 MB service.
"""
import re
import unicodedata
from collections import Counter
from hashlib import blake2b
from pathlib import Path

import numpy as np

_TOKEN = re.compile(r"(?u)\b\w\w+\b")


def _hash(term: str) -> int:
    return int.from_bytes(blake2b(term.encode("utf-8"), digest_size=8).digest(), "little")


def terms(text: str) -> list[str]:
    """Words and word pairs, as TfidfVectorizer(strip_accents="unicode", ngram_range=(1, 2))."""
    text = text.lower()
    if not text.isascii():
        text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    words = _TOKEN.findall(text)
    return words + [f"{a} {b}" for a, b in zip(words, words[1:])]


class Scorer:
    """A TF-IDF vocabulary with one or more linear outputs."""

    def __init__(self, path: str | Path):
        """Load the arrays written by an export function."""
        with np.load(path, allow_pickle=False) as data:
            self.hashes, self.idf = data["hashes"], data["idf"]
            self.weights, self.intercept = data["weights"], data["intercept"]
            self.names = data["names"].tolist()
            self.platt = data["platt"].tolist()

    def raw(self, text: str) -> np.ndarray:
        """Linear outputs for one text, one per name."""
        counts = Counter(terms(text))
        keys = np.fromiter((_hash(t) for t in counts), np.uint64, len(counts))
        at = np.minimum(np.searchsorted(self.hashes, keys), len(self.hashes) - 1)
        known = self.hashes[at] == keys
        tf = np.fromiter(counts.values(), float, len(counts))[known]
        x = (1 + np.log(tf)) * self.idf[at[known]]
        norm = np.linalg.norm(x)
        if norm:
            x = x / norm
        return self.weights[:, at[known]] @ x + self.intercept

    def probability(self, text: str) -> float:
        """Probability of a positive review (sentiment export only)."""
        a, b = self.platt
        return float(1 / (1 + np.exp(a * self.raw(text)[0] + b)))


def _save(path: Path, vec, weights, intercept, names: list[str], platt=(-1.0, 0.0)) -> None:
    expected = {"ngram_range": (1, 2), "sublinear_tf": True, "strip_accents": "unicode",
                "norm": "l2", "lowercase": True, "stop_words": None, "binary": False,
                "use_idf": True, "analyzer": "word", "token_pattern": r"(?u)\b\w\w+\b"}
    if different := {k for k, v in expected.items() if vec.get_params()[k] != v}:
        raise ValueError(f"Scorer does not reproduce vectorizer settings {sorted(different)}")
    words = vec.get_feature_names_out()
    hashes = np.fromiter((_hash(w) for w in words), np.uint64, len(words))
    order = np.argsort(hashes)
    np.savez(path, hashes=hashes[order], idf=vec.idf_[order].astype(np.float32),
             weights=np.atleast_2d(weights)[:, order].astype(np.float32),
             intercept=np.atleast_1d(intercept).astype(float), names=np.array(names),
             platt=np.array(platt, dtype=float))


def export_sentiment(model, path: str | Path) -> None:
    """From a logistic regression pipeline, or a sigmoid-calibrated linear SVM pipeline."""
    platt = (-1.0, 0.0)  # p = 1 / (1 + exp(a * d + b)); this is the plain logistic function
    if hasattr(model, "calibrated_classifiers_"):
        (calibrated,) = model.calibrated_classifiers_
        (sigmoid,) = calibrated.calibrators
        platt = (sigmoid.a_, sigmoid.b_)
        model = calibrated.estimator.estimator  # unwrap FrozenEstimator
    vec, linear = model[0], model[-1]
    _save(Path(path), vec, linear.coef_, linear.intercept_, ["positive"], platt)


def export_aspects(model, path: str | Path) -> None:
    """From the aspect model: a shared vectorizer and one ridge head per aspect."""
    heads = model.heads
    _save(Path(path), model.vec, np.vstack([h.coef_ for h in heads.values()]),
          np.array([h.intercept_ for h in heads.values()]), list(heads))
