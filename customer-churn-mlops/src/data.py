"""Generate, load, and split the synthetic telecom churn dataset."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "churn.csv"
TARGET_COLUMN = "churn"
RANDOM_STATE = 42
TEST_SIZE = 0.20


def generate_churn_data(
    n_samples: int = 2_000, random_state: int = RANDOM_STATE
) -> pd.DataFrame:
    """Generate the deterministic teaching dataset from the starter notebook."""
    rng = np.random.default_rng(random_state)

    age = rng.integers(18, 80, n_samples)
    tenure = rng.integers(0, 73, n_samples)
    monthly_charges = np.clip(rng.normal(70, 22, n_samples), 18, 130)
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_samples,
        p=[0.55, 0.25, 0.20],
    )
    internet_service = rng.choice(
        ["DSL", "Fiber optic", "No"], size=n_samples, p=[0.35, 0.50, 0.15]
    )
    payment_method = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        size=n_samples,
        p=[0.35, 0.15, 0.25, 0.25],
    )
    paperless_billing = rng.choice(["Yes", "No"], size=n_samples, p=[0.65, 0.35])

    # The synthetic churn probability depends on tenure, contract and billing.
    log_odds = (
        -1.35
        + 1.05 * (contract == "Month-to-month")
        - 0.035 * tenure
        + 0.012 * (monthly_charges - 70)
        + 0.30 * (payment_method == "Electronic check")
        + 0.18 * (internet_service == "Fiber optic")
        + 0.15 * (paperless_billing == "Yes")
    )
    churn_probability = 1 / (1 + np.exp(-log_odds))
    churn = rng.binomial(1, churn_probability)

    customers = pd.DataFrame(
        {
            "age": age,
            "tenure_months": tenure,
            "monthly_charges": monthly_charges.round(2),
            "contract": contract,
            "internet_service": internet_service,
            "payment_method": payment_method,
            "paperless_billing": paperless_billing,
            TARGET_COLUMN: churn,
        }
    )

    for column in ("monthly_charges", "internet_service", "payment_method"):
        missing = rng.random(n_samples) < 0.025
        customers.loc[missing, column] = np.nan

    return customers


def load_churn_data() -> pd.DataFrame:
    """Load the CSV when present or generate the same dataset in memory."""
    if DATA_PATH.is_file():
        return pd.read_csv(DATA_PATH)
    return generate_churn_data()


def split_features_target(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return the input features and the binary churn target."""
    return data.drop(columns=TARGET_COLUMN), data[TARGET_COLUMN]


def split_train_test(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Hold out 20% of the data while preserving class proportions."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    return X_train, X_test, y_train, y_test


def main() -> None:
    """Write the teaching dataset to the project's raw data directory."""
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    generate_churn_data().to_csv(DATA_PATH, index=False)
    print(f"Dataset saved to {DATA_PATH}")


if __name__ == "__main__":
    main()
