from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

DATA_DIR = Path(__file__).resolve().parent / "data"
RUL_CAP = 125

SENSORS = [
    ("T2", "Fan inlet temperature", "°C"),
    ("T24", "LPC outlet temperature", "°C"),
    ("T30", "HPC outlet temperature", "°C"),
    ("T50", "LPT outlet temperature", "°C"),
    ("P2", "Fan inlet pressure", "bar"),
    ("P15", "Bypass duct pressure", "bar"),
    ("P30", "HPC outlet pressure", "bar"),
    ("Nf", "Fan speed", "rpm"),
    ("Nc", "Core speed", "rpm"),
    ("epr", "Engine pressure ratio", "-"),
    ("Ps30", "HPC outlet static pressure", "bar"),
    ("phi", "Fuel flow to Ps30 ratio", "pps/psi"),
    ("NRf", "Corrected fan speed", "rpm"),
    ("NRc", "Corrected core speed", "rpm"),
    ("BPR", "Bypass ratio", "-"),
    ("farB", "Burner fuel-air ratio", "-"),
    ("htBleed", "Bleed enthalpy", "-"),
    ("Nf_dmd", "Demanded fan speed", "rpm"),
    ("PCNfR_dmd", "Demanded corrected fan speed", "rpm"),
    ("W31", "HPT coolant bleed", "lbm/s"),
    ("W32", "LPT coolant bleed", "lbm/s"),
]

ALL_SENSORS = [name for name, _, _ in SENSORS]
LABELS = {name: label for name, label, _ in SENSORS}
UNITS = {name: unit for name, _, unit in SENSORS}
COLUMNS = ["engine", "cycle", "setting1", "setting2", "setting3"] + ALL_SENSORS


def convert_units(df):
    """Convert temperatures from Rankine to Celsius and pressures from psia to bar."""
    df = df.copy()
    for name in ("T2", "T24", "T30", "T50"):
        df[name] = (df[name] - 491.67) * 5 / 9
    for name in ("P2", "P15", "P30", "Ps30"):
        df[name] = df[name] * 0.0689476
    return df


def load_data(data_dir=DATA_DIR):
    """Load FD001 train/test/RUL files, convert units, and drop constant sensors."""
    data_dir = Path(data_dir)
    train = convert_units(pd.read_csv(data_dir / "train_FD001.txt", sep=r"\s+", header=None, names=COLUMNS))
    test = convert_units(pd.read_csv(data_dir / "test_FD001.txt", sep=r"\s+", header=None, names=COLUMNS))
    rul_values = pd.read_csv(data_dir / "RUL_FD001.txt", header=None, names=["rul"])["rul"]

    train["rul"] = train.groupby("engine")["cycle"].transform("max") - train["cycle"]
    flat = [s for s in ALL_SENSORS if train[s].nunique() <= 2]
    active_sensors = [s for s in ALL_SENSORS if s not in flat]

    engine_ids = test.groupby("engine")["cycle"].max().index
    test_rul = pd.Series(rul_values.values, index=engine_ids, name="rul")
    return train, test, test_rul, active_sensors


def train_and_evaluate(data_dir=DATA_DIR):
    """Train Random Forest and Linear Regression models and evaluate on the 100 test engines."""
    train, test, test_rul, sensors = load_data(data_dir)
    X_train = train[sensors]
    y_train = train["rul"].clip(upper=RUL_CAP)
    last_cycles = test.groupby("engine").tail(1).set_index("engine")

    models = {
        "Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=-1),
        "Linear Regression": LinearRegression(),
    }
    predictions, metrics = {}, {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = pd.Series(model.predict(last_cycles[sensors]), index=last_cycles.index, name=name)
        predictions[name] = pred
        metrics[name] = {
            "rmse": float(root_mean_squared_error(test_rul, pred)),
            "mae": float(mean_absolute_error(test_rul, pred)),
            "within_20": float(((pred - test_rul).abs() <= 20).mean() * 100),
        }

    return {
        "train": train, "test": test, "test_rul": test_rul, "sensors": sensors,
        "models": models, "predictions": predictions, "metrics": metrics,
        "fleet_median": train.groupby("cycle")[sensors].median(),
    }
