"""Real-time sequential anomaly detection using a trained Gaussian HMM.

Loads the calibrated HMM bundle (``models/hmm_model.joblib``) and processes
the continuous test stream (``data/sensor_test_stream.csv``) step-by-step via
a sliding window of length ``window_size``. Window-level log-likelihood alerts
are aggregated back to point-level flags (``predicted_anomaly``) via consensus
voting over each timestep's covering windows, evaluated against ``is_anomaly``,
and exported to ``results/detected_anomalies.csv``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd


def score_sliding_windows(
    model,
    X: np.ndarray,
    window_size: int,
) -> np.ndarray:
    """Compute step-by-step (stride=1) sliding-window log-likelihoods."""
    n_steps = len(X)
    if n_steps < window_size:
        raise ValueError(
            f"Stream length ({n_steps}) is shorter than window_size ({window_size})."
        )
    return np.array(
        [float(model.score(X[start : start + window_size])) for start in range(n_steps - window_size + 1)],
        dtype=float,
    )


def align_windows_to_points(
    window_scores: np.ndarray,
    n_steps: int,
    window_size: int,
    threshold: float,
    consensus_ratio: float = 0.90,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align window-level anomaly flags back to point-level predictions.

    For each anomalous window (``score < threshold``), all timesteps inside that
    window receive an anomaly vote. A timestep is flagged as ``predicted_anomaly = 1``
    when at least ``consensus_ratio`` of its covering windows are anomalous, which
    prevents boundary bleed from isolated extreme points while preserving recall.
    """
    window_flags = window_scores < threshold
    anomaly_votes = np.zeros(n_steps, dtype=float)
    score_accum = np.zeros(n_steps, dtype=float)
    cover_counts = np.zeros(n_steps, dtype=float)

    for start, (score, is_anom) in enumerate(zip(window_scores, window_flags)):
        end = start + window_size
        if is_anom:
            anomaly_votes[start:end] += 1.0
        score_accum[start:end] += score
        cover_counts[start:end] += 1.0

    mean_window_ll = score_accum / cover_counts
    vote_ratio = anomaly_votes / cover_counts
    predicted_anomaly = (vote_ratio >= consensus_ratio).astype(int)
    return predicted_anomaly, vote_ratio, mean_window_ll


def compute_classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> Dict[str, float]:
    """Compute Precision, Recall, F1-Score, FPR, and confusion matrix counts."""
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
    }


def run_detection(
    model_path: Path = Path("models/hmm_model.joblib"),
    test_path: Path = Path("data/sensor_test_stream.csv"),
    output_path: Path = Path("results/detected_anomalies.csv"),
    consensus_ratio: float = 0.90,
) -> Dict[str, float]:
    """Load trained HMM bundle, score test stream, evaluate, and save CSV."""
    bundle = joblib.load(model_path)
    model = bundle["model"]
    window_size = int(bundle["window_size"])
    threshold = float(bundle["threshold"])

    test_df = pd.read_csv(test_path)
    X_test = test_df["sensor_reading"].to_numpy(dtype=float).reshape(-1, 1)
    y_true = test_df["is_anomaly"].to_numpy(dtype=int)

    window_scores = score_sliding_windows(model, X_test, window_size=window_size)
    predicted_anomaly, vote_ratio, mean_window_ll = align_windows_to_points(
        window_scores=window_scores,
        n_steps=len(X_test),
        window_size=window_size,
        threshold=threshold,
        consensus_ratio=consensus_ratio,
    )
    viterbi_states = model.predict(X_test)

    metrics = compute_classification_metrics(y_true=y_true, y_pred=predicted_anomaly)

    enriched_df = test_df.copy()
    enriched_df["predicted_state"] = viterbi_states
    enriched_df["window_log_likelihood"] = np.round(mean_window_ll, 4)
    enriched_df["anomaly_vote_ratio"] = np.round(vote_ratio, 4)
    enriched_df["predicted_anomaly"] = predicted_anomaly

    output_path.parent.mkdir(parents=True, exist_ok=True)
    enriched_df.to_csv(output_path, index=False)

    n_windows = len(window_scores)
    n_anom_windows = int(np.sum(window_scores < threshold))
    print("=" * 68)
    print("REAL-TIME HMM SLIDING-WINDOW ANOMALY DETECTION REPORT")
    print("=" * 68)
    print(f"Model Artifact      : {model_path}")
    print(f"Test Stream         : {test_path} ({len(test_df)} timesteps)")
    print(f"Window Size         : {window_size} timesteps (stride=1)")
    print(f"Threshold           : {threshold:.2f}")
    print(f"Consensus Vote Ratio: {consensus_ratio:.2f}")
    print(f"Anomalous Windows   : {n_anom_windows} / {n_windows}")
    print("-" * 68)
    print("Point-Level Evaluation vs. Ground Truth (is_anomaly):")
    print(f"  Precision           : {metrics['precision']:.4f}")
    print(f"  Recall              : {metrics['recall']:.4f}")
    print(f"  F1-Score            : {metrics['f1']:.4f}")
    print(f"  False Positive Rate : {metrics['fpr']:.4f} ({100.0 * metrics['fpr']:.2f}%)")
    print(
        f"  Confusion Matrix    : TP={metrics['tp']}, FP={metrics['fp']}, "
        f"FN={metrics['fn']}, TN={metrics['tn']}"
    )
    print("-" * 68)
    print(f"Saved enriched stream to: {output_path}")
    print("=" * 68)

    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run sliding-window HMM anomaly detection on test sensor stream."
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("models/hmm_model.joblib"),
        help="Path to trained HMM joblib bundle.",
    )
    parser.add_argument(
        "--test-path",
        type=Path,
        default=Path("data/sensor_test_stream.csv"),
        help="Path to labeled test stream CSV.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("results/detected_anomalies.csv"),
        help="Destination path for enriched detection CSV.",
    )
    parser.add_argument(
        "--consensus-ratio",
        type=float,
        default=0.90,
        help="Minimum fraction of covering anomalous windows to flag a point (default: 0.90).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_detection(
        model_path=args.model_path,
        test_path=args.test_path,
        output_path=args.output_path,
        consensus_ratio=args.consensus_ratio,
    )

