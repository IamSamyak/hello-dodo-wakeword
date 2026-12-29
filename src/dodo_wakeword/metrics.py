"""Wakeword clip and continuous-audio metrics."""
from collections.abc import Iterable


def threshold_metrics(positive_scores: Iterable[float], negative_scores: Iterable[float],
                      threshold: float, negative_hours: float) -> dict[str, float | int]:
    pos, neg = list(positive_scores), list(negative_scores)
    tp = sum(score >= threshold for score in pos)
    fn = len(pos) - tp
    fp = sum(score >= threshold for score in neg)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / len(pos) if pos else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"threshold": threshold, "precision": precision, "recall": recall, "f1": f1,
            "false_positives": fp, "false_negatives": fn,
            "false_positives_per_hour": fp / negative_hours if negative_hours > 0 else float("inf")}
