"""Train an MLP to predict link metrics from the grouped-pair simulation.

The input ``pairs.npy`` file stores one record per transmitter/receiver link,
including its time slot and the distances from the other active transmitters
to the link's receiver. This trainer uses those geometry features and splits
by trial so links from one trial cannot appear in both training and test sets.

Run from any directory with:
    python MLP/train_mlp_pairs.py
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "pairs.npy"
OUTPUT_DIR = Path(__file__).resolve().parent
FEATURE_NAMES = (
    "distance",
    "active_links",
    "interferer_distance_1",
    "interferer_distance_2",
)
TARGET_NAMES = ("fspl_db", "sinr_db", "capacity_bps")
REQUIRED_FIELDS = {
    "trial_num",
    "slot_num",
    "active_links",
    "t_count",
    "r_count",
    "tx_idx",
    "rx_idx",
    "distance",
    "interferer_distance_1",
    "interferer_distance_2",
    "fspl",
    "sinr_db",
    "capacity",
}


def load_pair_results(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load grouped records and return geometry features, targets, trials, and identities."""
    data = np.load(path, allow_pickle=False)
    if data.dtype.names is None:
        raise ValueError(f"{path} does not contain a structured NumPy array")

    missing_fields = REQUIRED_FIELDS.difference(data.dtype.names)
    if missing_fields:
        raise ValueError(
            f"{path} is missing required fields: {', '.join(sorted(missing_fields))}"
        )
    if len(data) == 0:
        raise ValueError(f"No link records found in {path}")

    features = []
    targets = []
    trials = []
    for row in data:
        group_key = (int(row["trial_num"]), int(row["slot_num"]))
        active_links = int(row["active_links"])
        if active_links > 3:
            raise ValueError(
                f"Trial {group_key[0]}, slot {group_key[1]} has more than "
                "three simultaneous links; this trainer supports groups of up to three"
            )
        features.append(
            [
                float(row["distance"]),
                active_links,
                float(row["interferer_distance_1"]),
                float(row["interferer_distance_2"]),
            ]
        )
        targets.append(
            [float(row["fspl"]), float(row["sinr_db"]), float(row["capacity"])]
        )
        trials.append(group_key[0])

    feature_array = np.asarray(features, dtype=np.float64)
    target_array = np.asarray(targets, dtype=np.float64)
    if (
        not np.all(np.isfinite(feature_array))
        or not np.all(np.isfinite(target_array))
    ):
        raise ValueError(f"{path} contains non-finite feature or target values")
    if np.any(target_array[:, 2] <= 0):
        raise ValueError("All capacity targets must be positive to use log10 scaling")

    return (
        feature_array,
        target_array,
        np.asarray(trials, dtype=np.int32),
    )


def build_model() -> Pipeline:
    """Build the input-scaling and MLP pipeline."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPRegressor(
                    hidden_layer_sizes=(64, 32),
                    activation="relu",
                    solver="adam",
                    learning_rate_init=0.001,
                    max_iter=2000,
                    early_stopping=True,
                    validation_fraction=0.15,
                    random_state=42,
                ),
            ),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument(
        "--model",
        type=Path,
        default=OUTPUT_DIR / "mlp_pairs_data_rate.joblib",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=OUTPUT_DIR / "mlp_pairs_predictions.csv",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=OUTPUT_DIR / "mlp_pairs_summary.csv",
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=OUTPUT_DIR / "mlp_pairs_results.png",
    )
    args = parser.parse_args()

    features, raw_targets, trial_numbers = load_pair_results(args.data)
    if len(np.unique(trial_numbers)) < 2:
        raise ValueError("At least two distinct trials are required for a train/test split")

    targets = raw_targets.copy()
    targets[:, 2] = np.log10(targets[:, 2])
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_indices, test_indices = next(
        split.split(features, targets, groups=trial_numbers)
    )
    if len(train_indices) == 0 or len(test_indices) == 0:
        raise ValueError("The trial split produced an empty training or test set")

    target_scaler = StandardScaler()
    scaled_train_targets = target_scaler.fit_transform(targets[train_indices])
    model = build_model()
    model.fit(features[train_indices], scaled_train_targets)

    predicted = target_scaler.inverse_transform(model.predict(features[test_indices]))
    actual = targets[test_indices].copy()
    predicted[:, 2] = np.power(10.0, predicted[:, 2])
    actual[:, 2] = np.power(10.0, actual[:, 2])

    args.model.parent.mkdir(parents=True, exist_ok=True)
    args.predictions.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.plot.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "target_scaler": target_scaler,
            "feature_names": FEATURE_NAMES,
            "target_names": TARGET_NAMES,
        },
        args.model,
    )

    metric_rows = []
    for index, target_name in enumerate(TARGET_NAMES):
        actual_values = actual[:, index]
        predicted_values = predicted[:, index]
        absolute_error = np.abs(predicted_values - actual_values)
        mape = (
            float(np.mean(absolute_error / actual_values) * 100)
            if np.all(actual_values > 0)
            else float("nan")
        )
        metric_rows.append(
            (
                target_name,
                float(mean_absolute_error(actual_values, predicted_values)),
                float(np.sqrt(mean_squared_error(actual_values, predicted_values))),
                float(r2_score(actual_values, predicted_values)),
                float(np.median(absolute_error)),
                mape,
            )
        )

    with args.summary.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(["target", "mae", "rmse", "r2", "median_abs_error", "mape_pct"])
        writer.writerows(metric_rows)

    with args.predictions.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(
            [
                "trial",
                "slot",
                "tx_idx",
                "rx_idx",
                "actual_fspl_db",
                "predicted_fspl_db",
                "actual_sinr_db",
                "predicted_sinr_db",
                "actual_capacity_bps",
                "predicted_capacity_bps",
            ]
        )
        test_records = np.load(args.data, allow_pickle=False)[test_indices]
        for record, actual_row, predicted_row in zip(
            test_records, actual, predicted
        ):
            writer.writerow(
                [
                    int(record["trial_num"]),
                    int(record["slot_num"]),
                    int(record["tx_idx"]),
                    int(record["rx_idx"]),
                    actual_row[0],
                    predicted_row[0],
                    actual_row[1],
                    predicted_row[1],
                    actual_row[2],
                    predicted_row[2],
                ]
            )

    actual_rate_mbps = actual[:, 2] / 1e6
    predicted_rate_mbps = predicted[:, 2] / 1e6
    lower = min(actual_rate_mbps.min(), predicted_rate_mbps.min())
    upper = max(actual_rate_mbps.max(), predicted_rate_mbps.max())
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(actual_rate_mbps, predicted_rate_mbps, alpha=0.7)
    axes[0].plot([lower, upper], [lower, upper], "k--", label="Perfect prediction")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Actual data rate (Mbps)")
    axes[0].set_ylabel("Predicted data rate (Mbps)")
    axes[0].set_title("Predicted vs actual")
    axes[0].grid(True, which="both", alpha=0.25)
    axes[0].legend()

    order = np.argsort(actual_rate_mbps)
    sample_numbers = np.arange(1, len(actual_rate_mbps) + 1)
    axes[1].plot(sample_numbers, actual_rate_mbps[order], label="Actual", linewidth=2)
    axes[1].plot(
        sample_numbers, predicted_rate_mbps[order], label="Predicted", linewidth=2
    )
    axes[1].set_xlabel("Test samples sorted by actual rate")
    axes[1].set_ylabel("Data rate (Mbps)")
    axes[1].set_title("Test-set rates")
    axes[1].legend()
    axes[1].grid(True, alpha=0.25)
    figure.tight_layout()
    figure.savefig(args.plot, dpi=150)
    plt.close(figure)

    print(f"Rows used: {len(features)} (train={len(train_indices)}, test={len(test_indices)})")
    print(f"Train trials: {len(np.unique(trial_numbers[train_indices]))}; "
          f"test trials: {len(np.unique(trial_numbers[test_indices]))}")
    print(f"Saved model: {args.model}")
    print(f"Saved test predictions: {args.predictions}")
    print(f"Saved summary metrics: {args.summary}")
    print(f"Saved plot: {args.plot}")
    print("\nTest-set metrics:")
    print(f"{'Target':<16} {'MAE':>14} {'RMSE':>14} {'R^2':>10}")
    for target_name, mae, rmse, r2, _, _ in metric_rows:
        print(f"{target_name:<16} {mae:>14.4f} {rmse:>14.4f} {r2:>10.4f}")


if __name__ == "__main__":
    main()
