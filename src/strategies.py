"""Majority vote (the only place eps_smooth exists) and a clean temperature calibrator."""
import numpy as np

from .calibrator import apply_temperature_scaling, fit_temperature


class MajorityVoteStrategy:
    def __init__(self, cardinality: int, eps_smooth: float = 0.0):
        self.cardinality = cardinality
        self.eps_smooth = eps_smooth

    def predict_proba(self, L: np.ndarray) -> np.ndarray:
        K = self.cardinality
        counts = np.stack([(L == c).sum(axis=1) for c in range(K)], axis=1).astype(float)
        has_vote = counts.sum(axis=1) > 0
        probs = np.full((len(L), K), 1.0 / K)
        smoothed = counts[has_vote] + self.eps_smooth
        probs[has_vote] = smoothed / smoothed.sum(axis=1, keepdims=True)
        return probs


class TemperatureCalibrator:
    """Global scalar T fitted by validation NLL. No smoothing of its own."""

    def __init__(self):
        self.temperature_ = 1.0

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "TemperatureCalibrator":
        self.temperature_ = fit_temperature(probs, y)
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        return apply_temperature_scaling(probs, self.temperature_)
