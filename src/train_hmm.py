"""Train a Gaussian Hidden Markov Model and calibrate the anomaly threshold.

Pipeline:
1. Load normal operating sensor data (``data/normal_sensor_train.csv``).
2. Perform model selection across ``n_components`` in ``[2, 3, 4, 5]`` using
   multi-restart EM (to avoid local optima) and compare log-likelihood, AIC,
   and BIC scores.
3. Select the optimal state count (minimizing BIC) and fit the final
   ``GaussianHMM`` on the full normal training sequence, canonicalizing state
   order by ascending mean and setting ``startprob_`` to the Markov stationary
   distribution for unbiased sliding-window scoring.
4. Score sliding windows (``window_size=30``, ``step=5``) on the normal
   training sequence and calibrate the anomaly threshold via 3-sigma rule
   (``mean - 3 * std``).
5. Persist the model artifact dictionary to ``models/hmm_model.joblib`` and
   print a detailed diagnostic summary.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM


def fit_best_hmm(
    X: np.ndarray,
    n_components: int,
    n_restarts: int = 10,
    n_iter: int = 200,
    base_seed: int = 42,
) -> GaussianHMM:
    """Fit a full-covariance GaussianHMM across multiple restarts and return the best."""
    best_model: GaussianHMM | None = None
    best_score = -np.inf

    for restart in range(n_restarts):
        model = GaussianHMM(
            n_components=n_components,
            covariance_type="full",
            n_iter=n_iter,
            random_state=base_seed + restart,
        )
        model.fit(X)
        score = float(model.score(X))
        if score > best_score:
            best_score = score
            best_model = model

    assert best_model is not None
    return best_model


def compute_stationary_distribution(transmat: np.ndarray) -> np.ndarray:
    """Compute the stationary distribution pi satisfying pi @ transmat = pi."""
    eigvals, eigvecs = np.linalg.eig(transmat.T)
    idx = int(np.argmin(np.abs(eigvals - 1.0)))
    stationary = np.real(eigvecs[:, idx])
    if float(stationary.sum()) < 0.0:
        stationary = -stationary
    stationary = np.maximum(stationary, 0.0)
    total = float(stationary.sum())
    if total <= 0.0:
        return np.full(transmat.shape[0], 1.0 / transmat.shape[0])
    return stationary / total


def canonicalize_states(model: GaussianHMM) -> GaussianHMM:
    """Sort hidden states by ascending emission mean and set stationary startprob."""
    order = np.argsort(model.means_.ravel())
    model.means_ = model.means_[order]
    model.covars_ = model.covars_[order]
    model.transmat_ = model.transmat_[np.ix_(order, order)]
    model.startprob_ = compute_stationary_distribution(model.transmat_)
    return model


def select_optimal_states(
    X: np.ndarray,
    state_range: Tuple[int, int] = (2, 5),
    n_restarts: int = 10,
    n_iter: int = 200,
    base_seed: int = 42,
) -> Tuple[int, List[Dict[str, float]], Dict[int, GaussianHMM]]:
    """Evaluate GaussianHMMs over candidate state counts using log-likelihood, AIC, and BIC."""
    results: List[Dict[str, float]] = []
    fitted_models: Dict[int, GaussianHMM] = {}

    for k in range(state_range[0], state_range[1] + 1):
        model = fit_best_hmm(
            X,
            n_components=k,
            n_restarts=n_restarts,
            n_iter=n_iter,
            base_seed=base_seed,
        )
        log_lik = float(model.score(X))
        aic = float(model.aic(X))
        bic = float(model.bic(X))
        converged = bool(model.monitor_.converged)

        results.append(
            {
                "n_components": k,
                "log_likelihood": log_lik,
                "aic": aic,
                "bic": bic,
                "converged": converged,
            }
        )
        fitted_models[k] = model

    best_entry = min(results, key=lambda r: r["bic"])
    optimal_k = int(best_entry["n_components"])
    return optimal_k, results, fitted_models


def compute_window_log_likelihoods(
    model: GaussianHMM,
    X: np.ndarray,
    window_size: int,
    step: int,
) -> np.ndarray:
    """Compute sequence log-likelihood across sliding windows."""
    if len(X) < window_size:
        raise ValueError(
            f"Sequence length ({len(X)}) is shorter than window_size ({window_size})."
        )
    scores = [
        float(model.score(X[start : start + window_size]))
        for start in range(0, len(X) - window_size + 1, step)
    ]
    return np.asarray(scores, dtype=float)


def print_model_selection_table(
    results: List[Dict[str, float]], optimal_k: int
) -> None:
    """Print AIC/BIC and log-likelihood comparison table."""
    print("=" * 72)
    print("HMM MODEL SELECTION (n_components = 2..5, covariance_type='full')")
    print("=" * 72)
    print(f"{'States':>6} | {'Log-Likelihood':>15} | {'AIC':>12} | {'BIC':>12} | {'Converged':>9}")
    print("-" * 72)
    for row in results:
        marker = " *" if int(row["n_components"]) == optimal_k else ""
        print(
            f"{int(row['n_components']):>6} | "
            f"{row['log_likelihood']:>15.2f} | "
            f"{row['aic']:>12.2f} | "
            f"{row['bic']:>12.2f} | "
            f"{str(bool(row['converged'])):>9}{marker}"
        )
    print("-" * 72)
    print(
        f"Selected optimal state count: {optimal_k} "
        "(minimizes BIC and balances fit vs. parameter complexity)."
    )


def print_training_summary(
    model: GaussianHMM,
    window_size: int,
    step: int,
    window_scores: np.ndarray,
    threshold: float,
    output_path: Path,
) -> None:
    """Print final trained HMM parameters and threshold calibration summary."""
    n_states = model.n_components
    default_names = ["Idle", "Normal Operating", "High Load"]
    state_names = (
        default_names
        if n_states == 3
        else [f"State {i}" for i in range(n_states)]
    )

    print("\n" + "=" * 72)
    print("TRAINED GAUSSIAN HMM SUMMARY")
    print("=" * 72)
    print(f"Chosen Hidden States : {n_states}")
    print(f"Sliding Window Size  : {window_size} timesteps (step={step})")
    print(f"Training Windows     : {len(window_scores)}")
    print("\nEmission Parameters (sorted by ascending mean):")
    for i, name in enumerate(state_names):
        mean_val = float(model.means_[i, 0])
        var_val = float(model.covars_[i, 0, 0])
        std_val = float(np.sqrt(var_val))
        stat_prob = float(model.startprob_[i])
        print(
            f"  State {i} ({name:<16}): "
            f"mean = {mean_val:6.2f}, var = {var_val:6.2f} (std = {std_val:5.2f}), "
            f"stationary prob = {stat_prob:.3f}"
        )

    print("\nTransition Probability Matrix (rows=from, cols=to):")
    header = "                  " + " ".join(f"{s:>16}" for s in state_names)
    print(header)
    for i, name in enumerate(state_names):
        row_str = " ".join(f"{p:16.4f}" for p in model.transmat_[i])
        print(f"  {name:<16} {row_str}")

    mean_ll = float(window_scores.mean())
    std_ll = float(window_scores.std())
    p1_ll = float(np.percentile(window_scores, 1))
    p2_ll = float(np.percentile(window_scores, 2))
    min_ll = float(window_scores.min())

    print("\nSliding-Window Log-Likelihood Distribution (Normal Train):")
    print(f"  Mean   : {mean_ll:8.2f}")
    print(f"  Std    : {std_ll:8.2f}")
    print(f"  Min    : {min_ll:8.2f}")
    print(f"  1st pct: {p1_ll:8.2f}")
    print(f"  2nd pct: {p2_ll:8.2f}")
    print(f"  Calibrated Anomaly Threshold (mean - 3*std): {threshold:.2f}")
    print(f"\nSaved model bundle to: {output_path}")
    print("=" * 72)


def train_and_export(
    train_path: Path = Path("data/normal_sensor_train.csv"),
    model_path: Path = Path("models/hmm_model.joblib"),
    window_size: int = 30,
    step: int = 5,
    n_restarts: int = 10,
    n_iter: int = 200,
    seed: int = 42,
) -> Path:
    """Run HMM model selection, training, threshold calibration, and export."""
    train_df = pd.read_csv(train_path)
    X_train = train_df["sensor_reading"].to_numpy(dtype=float).reshape(-1, 1)

    optimal_k, selection_results, fitted_models = select_optimal_states(
        X_train,
        state_range=(2, 5),
        n_restarts=n_restarts,
        n_iter=n_iter,
        base_seed=seed,
    )
    print_model_selection_table(selection_results, optimal_k)

    best_model = canonicalize_states(fitted_models[optimal_k])

    window_scores = compute_window_log_likelihoods(
        best_model, X_train, window_size=window_size, step=step
    )
    mean_ll = float(window_scores.mean())
    std_ll = float(window_scores.std())
    threshold = mean_ll - 3.0 * std_ll

    model_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": best_model,
        "window_size": window_size,
        "threshold": threshold,
        "step_size": step,
        "threshold_method": "mean_minus_3std",
        "train_window_stats": {
            "mean": mean_ll,
            "std": std_ll,
            "min": float(window_scores.min()),
            "p1": float(np.percentile(window_scores, 1)),
            "p2": float(np.percentile(window_scores, 2)),
        },
        "model_selection_results": selection_results,
    }
    joblib.dump(artifact, model_path)

    print_training_summary(
        model=best_model,
        window_size=window_size,
        step=step,
        window_scores=window_scores,
        threshold=threshold,
        output_path=model_path,
    )
    return model_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Gaussian HMM and calibrate anomaly threshold."
    )
    parser.add_argument(
        "--train-path",
        type=Path,
        default=Path("data/normal_sensor_train.csv"),
        help="Path to normal training CSV.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("models/hmm_model.joblib"),
        help="Destination path for saved joblib model bundle.",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=30,
        help="Sliding window length in timesteps (default: 30).",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=5,
        help="Sliding window stride in timesteps (default: 5).",
    )
    parser.add_argument(
        "--n-restarts",
        type=int,
        default=10,
        help="Number of EM restarts per state count (default: 10).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed (default: 42).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_and_export(
        train_path=args.train_path,
        model_path=args.model_path,
        window_size=args.window_size,
        step=args.step,
        n_restarts=args.n_restarts,
        seed=args.seed,
    )
