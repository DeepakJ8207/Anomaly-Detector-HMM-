"""Evaluate sliding-window anomaly detection predictions against ground-truth labels."""

from pathlib import Path
import sys
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def main() -> None:
    """Load detection results and print classification metrics and confusion matrix."""
    project_root = Path(__file__).resolve().parent
    results_path = project_root / "outputs" / "detection_results.csv"

    if not results_path.exists():
        print(
            f"Error: Results file not found at {results_path}. Run detect_anomalies.py first.",
            file=sys.stderr,
        )
        sys.exit(1)

    df = pd.read_csv(results_path)
    required_cols = ["is_anomaly", "predicted_anomaly"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        print(f"Error: Missing required columns in {results_path}: {missing}", file=sys.stderr)
        sys.exit(1)

    # Window-to-timestamp mapping:
    # Each causal sliding window ends at timestamp t (using readings [max(0, t - 29), t]).
    # Therefore, the anomaly score and binary prediction produced for that window are
    # assigned directly to timestamp t, giving a 1-to-1 alignment with is_anomaly[t].
    y_true = df["is_anomaly"].to_numpy()
    y_pred = df["predicted_anomaly"].to_numpy()

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    print("=== Anomaly Detection Evaluation Results ===")
    print("Mapping method: Causal window ending at timestamp t -> prediction at t")
    print(f"Total test timestamps : {len(y_true)}")
    print(f"Actual anomalies      : {int(y_true.sum())}")
    print(f"Predicted anomalies   : {int(y_pred.sum())}")
    print("-" * 44)
    print(f"Accuracy              : {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Precision             : {precision:.4f}")
    print(f"Recall                : {recall:.4f}")
    print(f"F1-score              : {f1:.4f}")
    print("-" * 44)
    print("Confusion Matrix (rows = Actual, cols = Predicted):")
    print(f"                 Pred Normal (0)  Pred Anomaly (1)")
    print(f"Actual Normal (0)       {tn:>6}           {fp:>6}")
    print(f"Actual Anomaly (1)      {fn:>6}           {tp:>6}")


if __name__ == "__main__":
    main()
