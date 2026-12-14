
"""
make_dataset.py - House Prices Kaggle Dataset

Day 47 - MLOps, Traffic Simulation and Drift Detection

Scenarios:
    live  : Normal production data
    drift : Simulated data drift and concept drift

Usage:
    python make_dataset.py --scenario live --n 500 --out data/live_normal.csv
    python make_dataset.py --scenario drift --n 500 --out data/live_drift.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


# Dataset configuration
SOURCE = Path(__file__).resolve().parent / "data" / "train.csv"

# Features used by the machine learning model
FEATURES = [
    "LotArea",
    "GrLivArea",
    "BedroomAbvGr",
    "FullBath",
    "OverallQual",
    "YearBuilt",
    "Neighborhood",
]

TARGET = "SalePrice"


# Generate simulated production data
def generate(
    n: int = 500,
    scenario: str = "live",
    seed: int | None = None,
) -> pd.DataFrame:

    if scenario not in {"live", "drift"}:
        raise ValueError("scenario harus live atau drift")

    if n <= 0:
        raise ValueError("Jumlah data harus lebih dari 0")

    if seed is None:
        seed = {
            "live": 4301,
            "drift": 4302,
        }[scenario]

    rng = np.random.default_rng(seed)

    # Load original Kaggle dataset
    if not SOURCE.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {SOURCE}"
        )

    df = pd.read_csv(SOURCE)

    # Validate required columns
    required_columns = FEATURES + [TARGET]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Kolom tidak ditemukan: {missing_columns}"
        )

    # Select model features and target
    df = df[required_columns].dropna().copy()

    # Ensure valid input values
    df = df[
        (df["LotArea"] > 0)
        & (df["GrLivArea"] > 0)
        & (df["BedroomAbvGr"].between(0, 20))
        & (df["FullBath"].between(0, 20))
        & (df["OverallQual"].between(1, 10))
        & (df["YearBuilt"].between(1800, 2026))
        & (df["SalePrice"] > 0)
    ]

    if df.empty:
        raise ValueError("Tidak ada data valid untuk simulasi")

    # Sample data from the original dataset
    df = df.sample(
        n=n,
        replace=True,
        random_state=seed,
    ).reset_index(drop=True)

    # Simulate data drift
    if scenario == "drift":

        # Larger land area
        df["LotArea"] = (
            df["LotArea"]
            * rng.uniform(1.20, 1.50, size=n)
        ).round().astype(int)

        # Larger living area
        df["GrLivArea"] = (
            df["GrLivArea"]
            * rng.uniform(1.10, 1.35, size=n)
        ).round().astype(int)

        # Higher overall house quality
        df["OverallQual"] = (
            df["OverallQual"] + 1
        ).clip(1, 10).astype(int)

        # Simulate concept drift:
        # property prices increase by 18%
        df["SalePrice"] = (
            df["SalePrice"] * 1.18
        ).round().astype("int64")

    # Ensure integer data types
    numeric_columns = [
        "LotArea",
        "GrLivArea",
        "BedroomAbvGr",
        "FullBath",
        "OverallQual",
        "YearBuilt",
        "SalePrice",
    ]

    df[numeric_columns] = (
        df[numeric_columns].astype("int64")
    )

    return df[FEATURES + [TARGET]]


def main() -> None:

    # Command-line arguments
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    ap.add_argument(
        "--n",
        type=int,
        default=500,
    )

    ap.add_argument(
        "--scenario",
        default="live",
        choices=["live", "drift"],
    )

    ap.add_argument(
        "--seed",
        type=int,
        default=None,
    )

    ap.add_argument(
        "--out",
        default=None,
    )

    args = ap.parse_args()

    # Set output path based on scenario
    default_output = {
        "live": "data/live_normal.csv",
        "drift": "data/live_drift.csv",
    }

    out = Path(
        args.out or default_output[args.scenario]
    )

    # Protect the original training dataset
    if out.resolve() == SOURCE.resolve():
        raise ValueError(
            "Dataset asli train.csv tidak boleh ditimpa."
        )

    # Generate simulated data
    df = generate(
        n=args.n,
        scenario=args.scenario,
        seed=args.seed,
    )

    # Save simulated dataset
    out.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(out, index=False)

    # Display summary
    print(
        f"[OK] {len(df)} baris "
        f"({args.scenario}) -> {out}"
    )

    print("\nDataset shape:")
    print(df.shape)

    print("\nDataset columns:")
    print(df.columns.tolist())

    print("\nSummary statistics:")
    print(
        df.describe()
        .T[["mean", "min", "max"]]
        .to_string()
    )


if __name__ == "__main__":
    main()
