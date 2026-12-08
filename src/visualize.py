"""Visualization script for Gaussian HMM sensor anomaly detection results.

Loads ``results/detected_anomalies.csv`` (and calibrated threshold metadata from
``models/hmm_model.joblib`` if available) and renders a high-resolution two-panel
diagnostic figure saved to ``results/anomaly_detection_plot.png``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def find_contiguous_spans(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Return inclusive-exclusive (start, end) index spans where mask is True."""
    spans: List[Tuple[int, int]] = []
    in_span = False
    start = 0
    for idx, val in enumerate(mask):
        if val and not in_span:
            start = idx
            in_span = True
        elif not val and in_span:
            spans.append((start, idx))
            in_span = False
    if in_span:
        spans.append((start, len(mask)))
    return spans


def resolve_threshold(
    model_path: Path, explicit_threshold: Optional[float]
) -> float:
    """Resolve the log-likelihood threshold from CLI or saved model artifact."""
    if explicit_threshold is not None:
        return float(explicit_threshold)
    if model_path.exists():
        bundle = joblib.load(model_path)
        if "threshold" in bundle:
            return float(bundle["threshold"])
    raise FileNotFoundError(
        "Could not resolve anomaly threshold: pass --threshold or provide models/hmm_model.joblib."
    )


def plot_anomaly_detection(
    results_path: Path = Path("results/detected_anomalies.csv"),
    model_path: Path = Path("models/hmm_model.joblib"),
    output_path: Path = Path("results/anomaly_detection_plot.png"),
    threshold: Optional[float] = None,
    dpi: int = 300,
) -> Path:
    """Generate and save the dual-panel sensor + log-likelihood anomaly plot."""
    df = pd.read_csv(results_path)
    thresh = resolve_threshold(model_path, threshold)

    t = np.arange(len(df))
    readings = df["sensor_reading"].to_numpy(dtype=float)
    ll_curve = df["window_log_likelihood"].to_numpy(dtype=float)
    pred_mask = df["predicted_anomaly"].to_numpy(dtype=int) == 1
    true_mask = df["is_anomaly"].to_numpy(dtype=int) == 1

    # Compute summary metrics for figure subtitle
    tp = int(np.sum(pred_mask & true_mask))
    fp = int(np.sum(pred_mask & ~true_mask))
    fn = int(np.sum(~pred_mask & true_mask))
    tn = int(np.sum(~pred_mask & ~true_mask))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    sns.set_theme(style="whitegrid", context="notebook")
    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        figsize=(15, 8.5),
        sharex=True,
        layout="constrained",
        gridspec_kw={"height_ratios": [1.25, 1.0]},
    )

    # --- Upper Subplot: Sensor Readings + Predicted Spans + Ground Truth ---
    ax_top.plot(
        t,
        readings,
        color="#1f4e79",
        linewidth=1.1,
        alpha=0.92,
        label="Sensor Reading",
        zorder=2,
    )

    pred_spans = find_contiguous_spans(pred_mask)
    for idx, (s, e) in enumerate(pred_spans):
        ax_top.axvspan(
            s,
            e - 1,
            color="#e11d48",
            alpha=0.20,
            label="HMM Flagged Region" if idx == 0 else None,
            zorder=1,
        )

    ax_top.scatter(
        t[true_mask],
        readings[true_mask],
        s=18,
        facecolors="none",
        edgecolors="#d97706",
        linewidths=0.9,
        alpha=0.9,
        label="Ground Truth Anomaly",
        zorder=3,
    )

    ax_top.set_ylabel("Sensor Reading", fontsize=11, fontweight="semibold")
    ax_top.set_title(
        "Real-Time Gaussian HMM Anomaly Detection on Continuous Sensor Stream",
        fontsize=14,
        fontweight="bold",
        pad=18,
    )
    ax_top.text(
        0.5,
        1.02,
        f"Precision: {precision:.3f}  |  Recall: {recall:.3f}  |  F1-Score: {f1:.3f}  |  FPR: {100.0 * fpr:.2f}%",
        transform=ax_top.transAxes,
        ha="center",
        va="bottom",
        fontsize=10,
        color="#334155",
    )
    ax_top.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)
    ax_top.grid(True, linestyle="--", alpha=0.45)

    # --- Lower Subplot: Rolling Window Log-Likelihood + Threshold ---
    y_floor = -380.0
    y_ceil = -35.0

    ax_bot.plot(
        t,
        ll_curve,
        color="#0f766e",
        linewidth=1.3,
        label="Rolling Window Log-Likelihood",
        zorder=3,
    )
    ax_bot.axhline(
        thresh,
        color="#dc2626",
        linestyle="--",
        linewidth=1.6,
        label=f"Anomaly Threshold ({thresh:.2f})",
        zorder=4,
    )
    ax_bot.fill_between(
        t,
        np.maximum(ll_curve, y_floor),
        thresh,
        where=(ll_curve < thresh),
        interpolate=True,
        color="#ef4444",
        alpha=0.22,
        label="Below Threshold",
        zorder=2,
    )

    # Annotate deep drops clipped below y_floor so their true magnitudes remain clear
    deep_spans = find_contiguous_spans(ll_curve < y_floor)
    for s, e in deep_spans:
        min_idx = int(s + np.argmin(ll_curve[s:e]))
        min_val = float(ll_curve[min_idx])
        ax_bot.annotate(
            f"min: {min_val:.0f}",
            xy=(min_idx, y_floor),
            xytext=(min_idx, y_floor + 32),
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="semibold",
            color="#991b1b",
            arrowprops={"arrowstyle": "->", "color": "#991b1b", "lw": 1.0},
            bbox={"boxstyle": "round,pad=0.2", "fc": "#fef2f2", "ec": "#fca5a5", "alpha": 0.9},
            zorder=5,
        )

    ax_bot.set_ylim(y_floor, y_ceil)
    ax_bot.set_xlim(0, len(df) - 1)
    ax_bot.set_xlabel("Timestep Index", fontsize=11, fontweight="semibold")
    ax_bot.set_ylabel("Window Log-Likelihood", fontsize=11, fontweight="semibold")
    ax_bot.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)
    ax_bot.grid(True, linestyle="--", alpha=0.45)

    sns.despine(fig=fig)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved anomaly detection visualization to: {output_path}")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize HMM anomaly detection results."
    )
    parser.add_argument(
        "--results-path",
        type=Path,
        default=Path("results/detected_anomalies.csv"),
        help="Path to detected_anomalies.csv.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("models/hmm_model.joblib"),
        help="Path to hmm_model.joblib (for reading threshold).",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("results/anomaly_detection_plot.png"),
        help="Destination PNG path.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional explicit log-likelihood threshold override.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Output image DPI (default: 300).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    plot_anomaly_detection(
        results_path=args.results_path,
        model_path=args.model_path,
        output_path=args.output_path,
        threshold=args.threshold,
        dpi=args.dpi,
    )
