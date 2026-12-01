"""Train Gaussian Hidden Markov Models on normal sensor data and select the best model using BIC."""

from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

FEATURES = ["Temperature", "Vibration", "Pressure"]
CANDIDATE_STATES = [2, 3, 4, 5]
N_ITER = 200
RANDOM_STATE = 42


def count_hmm_parameters(n_states: int, n_features: int) -> int:
    """Calculate the number of free parameters in a full-covariance Gaussian HMM."""
    start_prob_params = n_states - 1
    transition_params = n_states * (n_states - 1)
    mean_params = n_states * n_features
    cov_params = n_states * (n_features * (n_features + 1) // 2)
    return start_prob_params + transition_params + mean_params + cov_params


def compute_bic(model: GaussianHMM, X_scaled: np.ndarray) -> tuple[float, float]:
    """Return (log_likelihood, BIC) for a fitted GaussianHMM."""
    n_samples, n_features = X_scaled.shape
    log_likelihood = model.score(X_scaled)
    n_params = count_hmm_parameters(model.n_components, n_features)
    bic = -2.0 * log_likelihood + n_params * np.log(n_samples)
    return log_likelihood, bic


def load_training_data(csv_path: Path) -> pd.DataFrame:
    """Load and validate the normal sensor training dataset."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Training file not found: {csv_path}. Run generate_data.py first."
        )
    df = pd.read_csv(csv_path)
    missing = [col for col in FEATURES if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in training data: {missing}")
    if df[FEATURES].isnull().any().any():
        raise ValueError("Training data contains missing (NaN) sensor values.")
    return df


def main() -> None:
    """Preprocess normal data, compare candidate HMMs via BIC, and save the best model."""
    project_root = Path(__file__).resolve().parent
    data_path = project_root / "data" / "normal_sensor_data.csv"
    models_dir = project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "hmm_model.pkl"

    try:
        train_df = load_training_data(data_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    # Fit StandardScaler strictly on normal training data so test data cannot leak statistics.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(train_df[FEATURES].to_numpy())

    best_model = None
    best_n_states = None
    best_bic = float("inf")

    print("Comparing Gaussian HMM models on normal training data:")
    print(f"{'States':>6} | {'Log-Likelihood':>15} | {'Parameters':>10} | {'BIC':>14}")
    print("-" * 55)

    for n_states in CANDIDATE_STATES:
        model = GaussianHMM(
            n_components=n_states,
            covariance_type="full",
            n_iter=N_ITER,
            random_state=RANDOM_STATE,
        )
        model.fit(X_train_scaled)
        log_lik, bic = compute_bic(model, X_train_scaled)
        n_params = count_hmm_parameters(n_states, len(FEATURES))

        print(f"{n_states:>6} | {log_lik:>15.2f} | {n_params:>10} | {bic:>14.2f}")

        if bic < best_bic:
            best_bic = bic
            best_model = model
            best_n_states = n_states

    # Why the selected number of hidden states is appropriate:
    # The machine cycles through distinct normal operating regimes (e.g., idle,
    # standard load, and high load) with smooth transitions between them.
    # BIC penalizes extra parameters to prevent overfitting while rewarding
    # better data likelihood. Too few states (e.g., 2) underfit the operating
    # regimes, whereas too many states (e.g., 5) split single regimes into
    # redundant states and increase model complexity without meaningful gain.
    print("-" * 55)
    print(f"Selected {best_n_states} hidden states (lowest BIC = {best_bic:.2f}).")

    artifact = {
        "model": best_model,
        "scaler": scaler,
        "features": FEATURES,
        "n_states": best_n_states,
    }
    joblib.dump(artifact, model_path)
    print(f"Saved trained HMM model and scaler to: {model_path}")


if __name__ == "__main__":
    main()
