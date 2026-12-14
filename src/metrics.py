"""Метрика соревнования и подбор порогов."""
import numpy as np
import pandas as pd

from src.data import VERTICALS


def f1_exact(target: np.ndarray, predicted: np.ndarray) -> float:
    """F1 = 2C / (P + T) по точному совпадению текста цены."""
    total = (target != "NONE").sum() + (predicted != "NONE").sum()
    correct = ((target == predicted) & (predicted != "NONE")).sum()
    return float(2 * correct / total) if total else 0.0


def apply_thresholds(frame: pd.DataFrame, best: list, thresholds: dict) -> np.ndarray:
    return np.array([fragment if score > thresholds[vertical] else "NONE"
                     for (fragment, score), vertical in zip(best, frame.vertical)],
                    dtype=object)


def scores_by_vertical(frame: pd.DataFrame, predicted: np.ndarray) -> dict:
    result = {}
    for vertical in VERTICALS:
        mask = frame.vertical.values == vertical
        result[vertical] = f1_exact(frame.target.values[mask], predicted[mask])
    return result


def tune_thresholds(frame: pd.DataFrame, best: list,
                    grid: list) -> tuple[float, dict, dict]:
    """Подобрать порог каждой вертикали. Возвращает macro-F1, F1 и пороги."""
    thresholds, scores = {}, {}
    for value in np.arange(*grid):
        predicted = apply_thresholds(frame, best, dict.fromkeys(VERTICALS, value))
        for vertical, score in scores_by_vertical(frame, predicted).items():
            if score > scores.get(vertical, -1.0):
                scores[vertical], thresholds[vertical] = score, float(value)
    return float(np.mean(list(scores.values()))), scores, thresholds
