"""Detect anomalies in test sensor data using a causal sliding window and plot results."""

from pathlib import Path
import sys
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

WINDOW_SIZE = 30
THRESHOLD_PERCENTILE = 5


def load_csv(csv_path: Path, required_cols: list[str]) -> pd.DataFrame:
    """Load a CSV file and verify that required columns exist."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Required file not found: {csv_path}")
    df = pd.read_csv(csv_path)
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {csv_path.name}: {missing}")
    return df


def compute_window_scores(model, X_scaled: np.ndarray, window_size: int) -> np.ndarray:
    """
    Compute average log-likelihood per observation for causal sliding windows.

    For each index i, the window uses only readings from max(0, i - window_size + 1)
    to i (inclusive), so no future sensor readings are used. During the initial
    incomplete window (i < window_size - 1), all available readings up to i are scored.
    """
    n_samples = len(X_scaled)
    scores = np.empty(n_samples, dtype=float)

    for i in range(n_samples):
        start_idx = max(0, i - window_size + 1)
        window = X_scaled[start_idx : i + 1]
        # Divide total log-likelihood by window length so early shorter windows
        # remain on the same per-observation scale as full 30-reading windows.
        scores[i] = model.score(window) / len(window)

    return scores


def plot_detection_results(df: pd.DataFrame, output_path: Path) -> None:
    """Plot Temperature, Vibration, and Pressure with detected anomaly regions shaded."""
    timestamps = pd.to_datetime(df["Timestamp"])
    anomalies = df["predicted_anomaly"].to_numpy() == 1

    sensors = [
        ("Temperature", "Temperature (°C)", "tab:blue"),
        ("Vibration", "Vibration (mm/s)", "tab:green"),
        ("Pressure", "Pressure (kPa)", "tab:purple"),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)

    # Identify contiguous anomaly intervals so axvspan adds a single clean legend entry
    in_region = False
    start_time = None
    anomaly_spans = []
    for t, is_anom in zip(timestamps, anomalies):
        if is_anom and not in_region:
            start_time = t
            in_region = True
        elif not is_anom and in_region:
            anomaly_spans.append((start_time, t))
            in_region = False
    if in_region:
        anomaly_spans.append((start_time, timestamps.iloc[-1]))

    for ax, (col, ylabel, color) in zip(axes, sensors):
        ax.plot(timestamps, df[col], color=color, linewidth=1.3, label=col)
        for idx, (span_start, span_end) in enumerate(anomaly_spans):
            ax.axvspan(
                span_start,
                span_end,
                color="red",
                alpha=0.25,
                label="Detected Anomaly" if idx == 0 else None,
            )
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="upper right")

    axes[0].set_title("Machine Sensor Anomaly Detection Using Gaussian HMM", fontsize=14, fontweight="bold")
    axes[-1].set_xlabel("Timestamp")
    fig.autofmt_xdate()
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Run sliding-window anomaly detection and generate output CSV and plot."""
    project_root = Path(__file__).resolve().parent
    model_path = project_root / "models" / "hmm_model.pkl"
    normal_path = project_root / "data" / "normal_sensor_data.csv"
    test_path = project_root / "data" / "test_sensor_data.csv"
    outputs_dir = project_root / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        print(f"Error: Model file not found at {model_path}. Run train_model.py first.", file=sys.stderr)
        sys.exit(1)

    try:
        artifact = joblib.load(model_path)
        model = artifact["model"]
        scaler = artifact["scaler"]
        features = artifact["features"]

        normal_df = load_csv(normal_path, ["Timestamp"] + features)
        test_df = load_csv(test_path, ["Timestamp"] + features)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    # Apply the exact same training scaler and window scoring method to both datasets.
    X_normal_scaled = scaler.transform(normal_df[features].to_numpy())
    X_test_scaled = scaler.transform(test_df[features].to_numpy())

    train_window_scores = compute_window_scores(model, X_normal_scaled, WINDOW_SIZE)
    threshold = float(np.percentile(train_window_scores, THRESHOLD_PERCENTILE))

    test_window_scores = compute_window_scores(model, X_test_scaled, WINDOW_SIZE)
    predicted_anomalies = (test_window_scores < threshold).astype(int)

    results_df = test_df.copy()
    results_df["window_log_likelihood"] = np.round(test_window_scores, 6)
    results_df["threshold"] = round(threshold, 6)
    results_df["predicted_anomaly"] = predicted_anomalies

    results_path = outputs_dir / "detection_results.csv"
    plot_path = outputs_dir / "anomaly_detection.png"

    results_df.to_csv(results_path, index=False)
    plot_detection_results(results_df, plot_path)

    print(f"Threshold ({THRESHOLD_PERCENTILE}th percentile of normal window scores): {threshold:.4f}")
    print(f"Detected {int(predicted_anomalies.sum())} anomalous windows out of {len(results_df)} timestamps.")
    print(f"Saved detection results to: {results_path}")
    print(f"Saved visualization to:     {plot_path}")


if __name__ == "__main__":
    main()
