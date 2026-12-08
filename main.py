"""End-to-end pipeline runner for HMM-based machine sensor anomaly detection.

Executes all stages sequentially:
1. Generate synthetic normal training and anomalous test sensor streams if missing.
2. Perform HMM model selection (2-5 hidden states), fit the optimal 3-state
   GaussianHMM, and calibrate the sliding-window log-likelihood threshold.
3. Score the continuous test stream step-by-step and evaluate point-level metrics.
4. Render the dual-panel diagnostic visualization to ``results/anomaly_detection_plot.png``.
5. Print a concise final pipeline summary.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.detector import run_detection
from src.generate_sensor_data import generate_datasets
from src.train_hmm import train_and_export
from src.visualize import plot_anomaly_detection


def run_pipeline(force_regenerate: bool = False) -> None:
    """Run the full data generation, training, detection, and plotting pipeline."""
    data_dir = Path("data")
    train_path = data_dir / "normal_sensor_train.csv"
    test_path = data_dir / "sensor_test_stream.csv"
    model_path = Path("models/hmm_model.joblib")
    results_csv = Path("results/detected_anomalies.csv")
    plot_path = Path("results/anomaly_detection_plot.png")

    print("=" * 72)
    print("STEP 1/4: SENSOR DATA GENERATION")
    print("=" * 72)
    if force_regenerate or not (train_path.exists() and test_path.exists()):
        generate_datasets(output_dir=data_dir)
    else:
        print(
            f"Using existing datasets:\n  - {train_path}\n  - {test_path}"
        )

    print("\n" + "=" * 72)
    print("STEP 2/4: HMM TRAINING & THRESHOLD CALIBRATION")
    print("=" * 72)
    train_and_export(train_path=train_path, model_path=model_path)

    print("\n" + "=" * 72)
    print("STEP 3/4: SLIDING-WINDOW ANOMALY DETECTION")
    print("=" * 72)
    metrics = run_detection(
        model_path=model_path,
        test_path=test_path,
        output_path=results_csv,
    )

    print("\n" + "=" * 72)
    print("STEP 4/4: VISUALIZATION")
    print("=" * 72)
    plot_anomaly_detection(
        results_path=results_csv,
        model_path=model_path,
        output_path=plot_path,
    )

    print("\n" + "=" * 72)
    print("FINAL PIPELINE SUMMARY")
    print("=" * 72)
    print(f"Training Data : {train_path}")
    print(f"Test Stream   : {test_path}")
    print(f"Saved Model   : {model_path}")
    print(f"Detections CSV: {results_csv}")
    print(f"Diagnostic PNG: {plot_path}")
    print(
        f"Performance   : Precision={metrics['precision']:.4f} | "
        f"Recall={metrics['recall']:.4f} | "
        f"F1={metrics['f1']:.4f} | "
        f"FPR={100.0 * metrics['fpr']:.2f}%"
    )
    print("=" * 72)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the complete Gaussian HMM sensor anomaly detection pipeline."
    )
    parser.add_argument(
        "--force-regenerate",
        action="store_true",
        help="Regenerate synthetic datasets even if CSV files already exist.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(force_regenerate=args.force_regenerate)

