"""Synthetic industrial sensor data generator for HMM anomaly detection.

Generates two time-series datasets modeling continuous machine vibration/temperature
readings across three latent operating regimes (Idle, Normal Operating, High Load):
1. ``data/normal_sensor_train.csv``: 3,000 timesteps of purely normal Markov regime
   switching and Gaussian emissions for unsupervised HMM training.
2. ``data/sensor_test_stream.csv``: 2,000 timesteps of normal operation punctuated by
   labeled industrial anomalies (sudden spikes, sensor freeze/flatlining, and rapid
   state-flapping oscillations) with a ground-truth ``is_anomaly`` column.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RegimeConfig:
    """Parameters defining the 3-state Gaussian HMM generative process."""

    state_names: Tuple[str, ...] = ("Idle", "Normal Operating", "High Load")
    means: np.ndarray = None  # type: ignore[assignment]
    stds: np.ndarray = None  # type: ignore[assignment]
    transition_matrix: np.ndarray = None  # type: ignore[assignment]
    initial_probs: np.ndarray = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.means is None:
            object.__setattr__(self, "means", np.array([20.0, 50.0, 80.0], dtype=float))
        if self.stds is None:
            object.__setattr__(self, "stds", np.array([1.2, 2.5, 4.0], dtype=float))
        if self.transition_matrix is None:
            object.__setattr__(
                self,
                "transition_matrix",
                np.array(
                    [
                        [0.960, 0.035, 0.005],
                        [0.025, 0.950, 0.025],
                        [0.005, 0.045, 0.950],
                    ],
                    dtype=float,
                ),
            )
        if self.initial_probs is None:
            object.__setattr__(
                self, "initial_probs", np.array([0.30, 0.45, 0.25], dtype=float)
            )


def simulate_normal_stream(
    n_steps: int,
    config: RegimeConfig,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate latent states and Gaussian sensor emissions for normal operation."""
    n_states = len(config.means)
    states = np.empty(n_steps, dtype=int)
    readings = np.empty(n_steps, dtype=float)

    states[0] = rng.choice(n_states, p=config.initial_probs)
    readings[0] = rng.normal(config.means[states[0]], config.stds[states[0]])

    for t in range(1, n_steps):
        prev_state = states[t - 1]
        states[t] = rng.choice(n_states, p=config.transition_matrix[prev_state])
        readings[t] = rng.normal(config.means[states[t]], config.stds[states[t]])

    return states, readings


def inject_anomalies(
    readings: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Inject realistic industrial anomalies into a baseline normal sensor stream.

    Anomaly modes injected:
      1. Sudden spikes / out-of-bounds readings (extreme amplitude surges & dropouts).
      2. Sensor freeze / flatlining (ADC stuck with near-zero variance off-mean).
      3. Rapid abnormal frequency oscillations (state flapping between Idle & High Load).
    """
    stream = readings.copy()
    n_steps = len(stream)
    is_anomaly = np.zeros(n_steps, dtype=int)

    # 1a. Sudden positive out-of-bounds surge burst (t=280..294)
    spike_start, spike_end = 280, 295
    stream[spike_start:spike_end] = rng.uniform(122.0, 148.0, size=spike_end - spike_start)
    is_anomaly[spike_start:spike_end] = 1

    # 1b. Sharp bipolar spike / dropout faults (t=1150..1164)
    dropout_start, dropout_end = 1150, 1165
    bipolar_pattern = np.where(
        np.arange(dropout_end - dropout_start) % 2 == 0,
        rng.uniform(130.0, 155.0, size=dropout_end - dropout_start),
        rng.uniform(-12.0, -2.0, size=dropout_end - dropout_start),
    )
    stream[dropout_start:dropout_end] = bipolar_pattern
    is_anomaly[dropout_start:dropout_end] = 1

    # 2a. Sensor freeze / flatlining at intermediate value (t=580..639)
    freeze1_start, freeze1_end = 580, 640
    stream[freeze1_start:freeze1_end] = 35.8 + rng.normal(
        0.0, 0.005, size=freeze1_end - freeze1_start
    )
    is_anomaly[freeze1_start:freeze1_end] = 1

    # 2b. Sensor freeze / flatlining between Normal & High Load (t=1450..1509)
    freeze2_start, freeze2_end = 1450, 1510
    stream[freeze2_start:freeze2_end] = 65.2 + rng.normal(
        0.0, 0.005, size=freeze2_end - freeze2_start
    )
    is_anomaly[freeze2_start:freeze2_end] = 1

    # 3a. Rapid state-flapping oscillation between Idle and High Load (t=850..909)
    flap1_start, flap1_end = 850, 910
    for idx, t in enumerate(range(flap1_start, flap1_end)):
        target_mean = 20.0 if idx % 2 == 0 else 80.0
        target_std = 1.2 if idx % 2 == 0 else 4.0
        stream[t] = rng.normal(target_mean, target_std)
    is_anomaly[flap1_start:flap1_end] = 1

    # 3b. Rapid 3-state cycling / chattering oscillation (t=1720..1779)
    flap2_start, flap2_end = 1720, 1780
    cycle_means = (20.0, 80.0, 20.0, 50.0, 80.0)
    cycle_stds = (1.2, 4.0, 1.2, 2.5, 4.0)
    for idx, t in enumerate(range(flap2_start, flap2_end)):
        k = idx % len(cycle_means)
        stream[t] = rng.normal(cycle_means[k], cycle_stds[k])
    is_anomaly[flap2_start:flap2_end] = 1

    return stream, is_anomaly


def generate_datasets(
    output_dir: Path,
    train_steps: int = 3000,
    test_steps: int = 2000,
    seed: int = 42,
) -> Tuple[Path, Path]:
    """Generate and persist the training and test sensor CSV datasets."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    config = RegimeConfig()

    # Training stream: purely normal operation
    train_states, train_readings = simulate_normal_stream(train_steps, config, rng)
    train_timestamps = pd.date_range(
        start="2026-01-01 00:00:00", periods=train_steps, freq="1s"
    )
    train_df = pd.DataFrame(
        {
            "timestamp": train_timestamps.strftime("%Y-%m-%d %H:%M:%S"),
            "sensor_reading": np.round(train_readings, 4),
        }
    )
    train_path = output_dir / "normal_sensor_train.csv"
    train_df.to_csv(train_path, index=False)

    # Test stream: baseline normal stream + injected industrial anomalies
    _, base_test_readings = simulate_normal_stream(test_steps, config, rng)
    test_readings, is_anomaly = inject_anomalies(base_test_readings, rng)
    test_start_ts = train_timestamps[-1] + pd.Timedelta(seconds=1)
    test_timestamps = pd.date_range(start=test_start_ts, periods=test_steps, freq="1s")
    test_df = pd.DataFrame(
        {
            "timestamp": test_timestamps.strftime("%Y-%m-%d %H:%M:%S"),
            "sensor_reading": np.round(test_readings, 4),
            "is_anomaly": is_anomaly,
        }
    )
    test_path = output_dir / "sensor_test_stream.csv"
    test_df.to_csv(test_path, index=False)

    # Report generation summary
    state_counts = np.bincount(train_states, minlength=len(config.state_names))
    print(f"Generated training dataset: {train_path} ({len(train_df)} rows)")
    for name, count in zip(config.state_names, state_counts):
        print(f"  - {name}: {count} steps ({100.0 * count / train_steps:.1f}%)")

    anomaly_count = int(test_df["is_anomaly"].sum())
    print(f"Generated test stream:      {test_path} ({len(test_df)} rows)")
    print(
        f"  - Normal steps: {test_steps - anomaly_count}, "
        f"Anomaly steps: {anomaly_count} ({100.0 * anomaly_count / test_steps:.1f}%)"
    )

    return train_path, test_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic machine sensor data for HMM anomaly detection."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data"),
        help="Directory to write generated CSV files (default: data).",
    )
    parser.add_argument(
        "--train-steps",
        type=int,
        default=3000,
        help="Number of normal timesteps for training (default: 3000).",
    )
    parser.add_argument(
        "--test-steps",
        type=int,
        default=2000,
        help="Number of timesteps for the test stream (default: 2000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_datasets(
        output_dir=args.output_dir,
        train_steps=args.train_steps,
        test_steps=args.test_steps,
        seed=args.seed,
    )

