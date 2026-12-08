# Machine Sensor Anomaly Detection with Hidden Markov Models

Real-time sequential anomaly detection for continuous industrial sensor streams using Gaussian Hidden Markov Models (`hmmlearn`). The pipeline models latent machine operating regimes, calibrates a statistical log-likelihood threshold via sliding windows, evaluates detections against labeled fault modes, and produces diagnostic visualizations.

## Problem Statement & Real-World Application

Industrial IoT (IIoT) monitoring in predictive maintenance relies on continuous telemetry (vibration RMS, spindle temperature, acoustic emission) from rotating machinery, CNC spindles, and compressors. Detecting early or transient faults—such as sudden mechanical impacts/spikes, frozen ADC sensors, or rapid control-loop chattering—prevents unplanned downtime and catastrophic asset failure.

In production, machines naturally switch between distinct operating modes (e.g., **Idle**, **Normal Operating**, and **High Load**), so healthy sensor streams are non-stationary and multi-modal rather than drawn from a single static Gaussian distribution.

## Methodological Rationale

Simple static thresholds (e.g., global $z$-score bounds or fixed min/max limits) fail in multi-regime industrial environments:
- **Wide static bounds** miss mid-range anomalies such as a **sensor freeze** stuck between Idle and Normal levels (`~35.8` or `~65.2`) or **rapid state flapping** between valid operating levels (`20 ↔ 80` every timestep).
- **Tight static bounds** trigger false alarms whenever the machine legitimately transitions into **High Load**.

A **Gaussian Hidden Markov Model (HMM)** models both:
1. **State-conditional emission distributions** $\mathcal{N}(\mu_k, \sigma_k^2)$ for each latent regime $k$, and
2. **Temporal transition dynamics** $A_{ij} = P(S_t = j \mid S_{t-1} = i)$, penalizing physically implausible rapid regime switching alongside out-of-distribution sensor readings.

## Hidden State Selection Rationale

In `src/train_hmm.py`, candidate `GaussianHMM(covariance_type='full', n_iter=200)` models with `n_components` from `2` to `5` are fit on 3,000 timesteps of normal operating data (`data/normal_sensor_train.csv`) using 10 EM restarts (`base_seed=42`) to avoid single-restart local optima:

| Hidden States | Log-Likelihood | AIC | BIC | Selected |
|---:|---:|---:|---:|:---:|
| 2 | -10523.37 | 21060.75 | 21102.79 | |
| **3** | **-7265.19** | **14558.38** | **14642.47** | **Yes** |
| 4 | -7256.53 | 14559.06 | 14697.21 | |
| 5 | -7252.23 | 14572.45 | 14776.67 | |

`n_components = 3` minimizes both **BIC** (`14642.47`) and **AIC** (`14558.38`), matching the three physical operating regimes recovered after canonical ordering by mean:
- **State 0 — Idle**: $\mu = 20.01$, $\sigma = 1.20$ (stationary prob `0.283`, self-transition `0.9540`)
- **State 1 — Normal Operating**: $\mu = 49.97$, $\sigma = 2.49$ (stationary prob `0.485`, self-transition `0.9619`)
- **State 2 — High Load**: $\mu = 80.18$, $\sigma = 3.72$ (stationary prob `0.231`, self-transition `0.9535`)

After training, `model.startprob_` is set to the Markov stationary distribution so sliding windows starting in any regime are scored without initial-state bias.

## Anomaly Detection Strategy

1. **Threshold Calibration (`src/train_hmm.py`)**:
   - The normal training sequence is segmented into 595 sliding windows (`window_size = 30`, `step = 5`).
   - Sequence log-likelihoods $\log P(X_{t:t+30} \mid \lambda)$ yield `mean = -73.45`, `std = 11.26`.
   - Using the 3-sigma statistical process control rule (`mean - 3 * std`), the anomaly threshold is set to **`-107.24`**.
2. **Real-Time Sliding-Window Scoring (`src/detector.py`)**:
   - Scores the 2,000-timestep test stream (`data/sensor_test_stream.csv`) with stride `1` (`1,971` windows), flagging `406` windows below `-107.24`.
   - Aggregates window-level flags back to point-level `predicted_anomaly` via consensus voting over covering windows (`consensus_ratio = 0.90`), eliminating edge bleed around anomaly boundaries while preserving sensitivity to spikes, freezes, and state-flapping oscillations.

## Results & Performance

Evaluated point-by-point against ground truth (`is_anomaly`) on the 2,000-timestep test stream (`270` anomalous timesteps across 6 fault events):

| Metric | Score |
|---|---:|
| **Precision** | **0.9366** |
| **Recall** | **0.9296** |
| **F1-Score** | **0.9331** |
| **False Positive Rate** | **0.98%** (`0.0098`) |
| **Confusion Matrix** | `TP=251`, `FP=17`, `FN=19`, `TN=1713` |

## Visualization

![HMM Anomaly Detection Diagnostic Plot](results/anomaly_detection_plot.png)

- **Upper panel**: Continuous sensor telemetry with red shaded HMM-flagged intervals and hollow amber ground-truth anomaly markers.
- **Lower panel**: Rolling window log-likelihood trajectory compared against the `-107.24` dashed red threshold, highlighting likelihood collapses across spikes, sensor freezes, and state-flapping bursts.

## Quickstart Guide

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Full Pipeline
```bash
python main.py
```

Optional flags:
- Force-regenerate synthetic datasets before training: `python main.py --force-regenerate`
- Run individual stages independently:
  - `python src/generate_sensor_data.py`
  - `python src/train_hmm.py`
  - `python src/detector.py`
  - `python src/visualize.py`

## Repository Structure

```text
hmm-sensor-anomaly-detector/
├── data/
│   ├── normal_sensor_train.csv      # 3,000 normal operating timesteps
│   └── sensor_test_stream.csv       # 2,000 test timesteps with labeled anomalies
├── models/
│   └── hmm_model.joblib             # Trained 3-state GaussianHMM & calibrated threshold
├── results/
│   ├── detected_anomalies.csv       # Point-level predictions & window log-likelihoods
│   └── anomaly_detection_plot.png   # Dual-panel diagnostic visualization
├── src/
│   ├── generate_sensor_data.py      # Synthetic multi-regime sensor & fault generator
│   ├── train_hmm.py                 # BIC/AIC state selection & threshold calibration
│   ├── detector.py                  # Sliding-window scoring & evaluation
│   └── visualize.py                 # High-resolution diagnostic plotting
├── main.py                          # End-to-end pipeline runner
├── requirements.txt
└── README.md
```
