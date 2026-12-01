"""Generate simulated normal and test machine sensor datasets."""

from pathlib import Path
import numpy as np
import pandas as pd

RANDOM_SEED = 42
NORMAL_SAMPLES = 2000
TEST_SAMPLES = 1000

# Normal operating states: (mean_temp, mean_vib, mean_press)
# Represents Idle/Low Load, Standard Load, and High Load regimes.
STATE_PARAMS = {
    0: {"temp": 60.0, "vib": 1.2, "press": 100.0},
    1: {"temp": 70.0, "vib": 2.0, "press": 115.0},
    2: {"temp": 78.0, "vib": 2.7, "press": 125.0},
}


def generate_normal_sequence(n_samples: int, rng: np.random.Generator) -> pd.DataFrame:
    """Simulate normal machine sensor readings across cyclic operating states."""
    states = []
    current_state = 0
    while len(states) < n_samples:
        duration = int(rng.integers(45, 95))
        states.extend([current_state] * duration)
        current_state = (current_state + 1) % 3
    states = np.array(states[:n_samples])

    # Smooth transitions with a short moving average to mimic physical inertia
    base_temp = np.array([STATE_PARAMS[s]["temp"] for s in states], dtype=float)
    base_vib = np.array([STATE_PARAMS[s]["vib"] for s in states], dtype=float)
    base_press = np.array([STATE_PARAMS[s]["press"] for s in states], dtype=float)

    kernel = np.ones(7) / 7.0
    smooth_temp = np.convolve(np.pad(base_temp, 3, mode="edge"), kernel, mode="valid")
    smooth_vib = np.convolve(np.pad(base_vib, 3, mode="edge"), kernel, mode="valid")
    smooth_press = np.convolve(np.pad(base_press, 3, mode="edge"), kernel, mode="valid")

    time_idx = np.arange(n_samples)
    temperature = smooth_temp + 0.8 * np.sin(2 * np.pi * time_idx / 120.0) + rng.normal(0.0, 0.9, n_samples)
    vibration = smooth_vib + 0.1 * np.sin(2 * np.pi * time_idx / 80.0) + rng.normal(0.0, 0.15, n_samples)
    pressure = smooth_press + 1.2 * np.cos(2 * np.pi * time_idx / 150.0) + rng.normal(0.0, 1.5, n_samples)

    # Keep physical sensor values realistic
    vibration = np.clip(vibration, 0.1, None)
    pressure = np.clip(pressure, 20.0, None)

    timestamps = pd.date_range(start="2026-01-01 00:00:00", periods=n_samples, freq="1min")

    return pd.DataFrame({
        "Timestamp": timestamps,
        "Temperature": np.round(temperature, 3),
        "Vibration": np.round(vibration, 3),
        "Pressure": np.round(pressure, 3),
    })


def inject_anomalies(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Inject realistic abnormal events into a copy of normal sensor data."""
    test_df = df.copy()
    n_samples = len(test_df)
    labels = np.zeros(n_samples, dtype=int)

    # 1. Sudden temperature increase (indices 180 to 229)
    idx1 = test_df.index[180:230]
    test_df.loc[idx1, "Temperature"] += np.linspace(12.0, 22.0, 50) + rng.normal(0.0, 1.0, 50)
    labels[180:230] = 1

    # 2. Unusual vibration burst (indices 400 to 454)
    idx2 = test_df.index[400:455]
    test_df.loc[idx2, "Vibration"] += rng.uniform(2.5, 4.2, 55)
    labels[400:455] = 1

    # 3. Unexpected pressure drop and oscillation (indices 620 to 674)
    idx3 = test_df.index[620:675]
    test_df.loc[idx3, "Pressure"] -= 32.0 + rng.normal(0.0, 4.0, 55)
    labels[620:675] = 1

    # 4. Continuous multi-sensor fault (indices 800 to 889)
    idx4 = test_df.index[800:890]
    test_df.loc[idx4, "Temperature"] += 18.0 + rng.normal(0.0, 1.2, 90)
    test_df.loc[idx4, "Vibration"] += 2.8 + rng.normal(0.0, 0.3, 90)
    test_df.loc[idx4, "Pressure"] -= 22.0 + rng.normal(0.0, 2.0, 90)
    labels[800:890] = 1

    test_df["Temperature"] = test_df["Temperature"].round(3)
    test_df["Vibration"] = test_df["Vibration"].clip(lower=0.1).round(3)
    test_df["Pressure"] = test_df["Pressure"].clip(lower=10.0).round(3)
    test_df["is_anomaly"] = labels

    return test_df


def main() -> None:
    """Generate and save normal training data and labeled test data."""
    project_root = Path(__file__).resolve().parent
    data_dir = project_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(RANDOM_SEED)

    normal_df = generate_normal_sequence(NORMAL_SAMPLES, rng)
    base_test_df = generate_normal_sequence(TEST_SAMPLES, rng)
    # Shift test timestamps to follow a later period
    base_test_df["Timestamp"] = pd.date_range(
        start="2026-01-03 00:00:00", periods=TEST_SAMPLES, freq="1min"
    )
    test_df = inject_anomalies(base_test_df, rng)

    normal_path = data_dir / "normal_sensor_data.csv"
    test_path = data_dir / "test_sensor_data.csv"

    normal_df.to_csv(normal_path, index=False)
    test_df.to_csv(test_path, index=False)

    anomaly_count = int(test_df["is_anomaly"].sum())
    print(f"Saved normal training data: {normal_path} ({len(normal_df)} rows)")
    print(f"Saved labeled test data:    {test_path} ({len(test_df)} rows, {anomaly_count} anomalous readings)")


if __name__ == "__main__":
    main()
