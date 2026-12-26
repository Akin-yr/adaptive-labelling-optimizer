"""Auto-accept triage with a per-predicted-class risk certificate."""
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import beta


@dataclass(frozen=True)
class LabelSpec:
    name: str
    descriptions: tuple[str, ...]


@dataclass
class Votes:
    """One source's proposal: a label, a score and an eligibility mask per row."""
    label: np.ndarray
    score: np.ndarray
    eligible: np.ndarray


@dataclass
class Diagnostic:
    """Optional veto: keep a row only if the prediction survives a perturbation."""
    name: str
    stable: np.ndarray

    def apply(self, votes: Votes) -> Votes:
        return Votes(votes.label, votes.score, votes.eligible & self.stable)


def cp_upper(errors: int, n: int, alpha: float = 0.05) -> float:
    """One-sided Clopper-Pearson upper bound on an error rate."""
    if n == 0 or errors >= n:
        return 1.0
    return float(beta.ppf(1 - alpha, errors + 1, n - errors))


def min_n_for_certificate(risk: float = 0.05, alpha: float = 0.05) -> int:
    """Smallest n at which zero observed errors certifies error <= risk."""
    return int(np.ceil(np.log(alpha) / np.log(1 - risk)))


def _fixed_sequence(score: np.ndarray, wrong: np.ndarray, risk: float, alpha: float, certified: bool):
    """Return the lowest accepted threshold, or None.

    certified: walk thresholds from strictest to loosest, starting at the first one with
    enough rows to certify (depends on scores only), and stop at the first failure.
    not certified: loosest threshold whose observed error is <= risk (no guarantee).
    """
    if score.size == 0:
        return None
    order = np.argsort(-score, kind="stable")
    s, w = score[order], np.cumsum(wrong[order])
    ends = np.r_[np.flatnonzero(np.diff(s)), s.size - 1]
    best = None
    if certified:
        for i in ends[ends + 1 >= min_n_for_certificate(risk, alpha)]:
            if cp_upper(int(w[i]), int(i + 1), alpha) > risk:
                break
            best = s[i]
    else:
        ok = ends[w[ends] / (ends + 1) <= risk]
        best = s[ok[-1]] if ok.size else None
    return best


@dataclass
class TriageRouter:
    K: int
    per_class: bool
    risk: float = 0.05
    alpha: float = 0.05
    certified: bool = True
    thresholds_: dict = field(default_factory=dict)

    def fit(self, v: Votes, y: np.ndarray) -> "TriageRouter":
        self.thresholds_ = {}
        wrong = (v.label != y).astype(float)
        args = (self.risk, self.alpha, self.certified)
        if not self.per_class:
            tau = _fixed_sequence(v.score[v.eligible], wrong[v.eligible], *args)
            if tau is None:
                return self
        for k in range(self.K):
            m = v.eligible & (v.label == k)
            if self.per_class:
                t = _fixed_sequence(v.score[m], wrong[m], *args)
                if t is not None:
                    self.thresholds_[k] = float(t)
            else:
                m = m & (v.score >= tau)
                n, e = int(m.sum()), int(wrong[m].sum())
                passed = cp_upper(e, n, self.alpha) <= self.risk if self.certified else (n > 0 and e / n <= self.risk)
                if passed:
                    self.thresholds_[k] = float(tau)
        return self

    def route(self, v: Votes) -> np.ndarray:
        accept = np.zeros(v.label.size, dtype=bool)
        for k, t in self.thresholds_.items():
            accept |= v.eligible & (v.label == k) & (v.score >= t)
        return accept

    def evaluate(self, v: Votes, y: np.ndarray) -> dict:
        acc = self.route(v)
        wrong = v.label != y
        per_class = {}
        for k in range(self.K):
            m = acc & (v.label == k)
            n, e = int(m.sum()), int((m & wrong).sum())
            per_class[k] = {"certified_on_valid": k in self.thresholds_, "n": n, "errors": e,
                            "error": e / n if n else None, "cp_upper": cp_upper(e, n, self.alpha) if n else None}
        return {
            "coverage": float(acc.mean()),
            "overall_error": float(wrong[acc].mean()) if acc.any() else None,
            "classes_certified": len(self.thresholds_),
            "classes_over_5pct": sum(1 for c in per_class.values() if c["n"] and c["error"] > self.risk),
            "per_class": per_class,
        }
