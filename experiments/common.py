import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ["semeval", "trec", "agnews", "youtube", "sms", "chemprot"]
SEEDS = [0, 1, 2, 3, 42]


# The TREC test split prefixes each question with its fine-grained gold label
# ("date When was ..."). Train and valid are clean.
TREC_TAGS = set("abb animal body city code color count country cremat currency date def desc dismed dist event exp food gr ind "
                "instru lang letter manner money mount ord other perc period plant product reason religion speed sport state "
                "substance symbol techmeth temp termeq title veh volsize weight word".split())


def strip_trec_prefix(data):
    out = []
    for x in data:
        tag, text = x["text"].split(" ", 1)
        if tag not in TREC_TAGS:
            raise ValueError(f"TREC test row without the expected label prefix: {x['text']!r}")
        out.append({**x, "text": text})
    return out


def load(ds):
    base = ROOT / "data" / "classification" / ds
    names = json.loads((base / "label.json").read_text(encoding="utf-8"))
    out = {"names": [names[str(i)] for i in range(len(names))], "K": len(names)}
    for s in ["train", "valid", "test"]:
        items = list(json.loads((base / f"{s}.json").read_text(encoding="utf-8")).values())
        out[s] = {"L": np.array([x["weak_labels"] for x in items]),
                  "y": np.array([x["label"] for x in items]),
                  "data": [x["data"] for x in items]}
    if ds == "trec":
        out["test"]["data"] = strip_trec_prefix(out["test"]["data"])
    return out


def fit_lm(L, K, epochs, seed):
    from snorkel.labeling.model import LabelModel
    lm = LabelModel(cardinality=K, verbose=False)
    lm.fit(L_train=L, n_epochs=epochs, lr=0.01, seed=seed, progress_bar=False)
    return lm


def rare_classes(y_train, K):
    """Proposal definition (train labels only): IR >= 5 and n < 100; minority class if K == 2."""
    n = np.bincount(y_train[y_train >= 0], minlength=K)
    if K == 2:
        return [int(n.argmin())]
    return [c for c in range(K) if n[c] > 0 and n.max() / n[c] >= 5 and n[c] < 100]
