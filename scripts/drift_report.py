
"""
scripts/drift_report.py - House Prices Kaggle Drift Detection

Compare training data with simulated production data.

Usage:
    python scripts/drift_report.py --current data/live_normal.csv
    python scripts/drift_report.py --current data/live_drift.csv
    python scripts/drift_report.py --current logs/api.jsonl

Drift detection:
    Numerical   : KS Test + PSI
    Categorical : Chi-Square Test + PSI

Status:
    DRIFT   : PSI >= 0.25
    WASPADA : PSI >= 0.10 or p-value < 0.05
    AMAN    : Otherwise

Exit code 1 indicates detected drift.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp


# Project directory
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    load_config,
)


# Drift detection thresholds
PSI_DRIFT = 0.25
PSI_WARN = 0.10
P_VALUE = 0.05


# Format house prices in USD
def format_usd(value: float) -> str:
    return f"${value:,.2f}"


# Numerical Population Stability Index
def psi(
    ref: pd.Series,
    cur: pd.Series,
    bins: int = 10,
) -> float:

    ref = ref.dropna()
    cur = cur.dropna()

    edges = np.unique(
        np.quantile(
            ref,
            np.linspace(0, 1, bins + 1),
        )
    )

    # Handle constant reference features
    if len(edges) < 2:
        return psi_categorical(ref, cur)

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_pct = (
        np.histogram(ref, edges)[0] / len(ref)
    )

    cur_pct = (
        np.histogram(cur, edges)[0] / len(cur)
    )

    # Avoid log(0)
    ref_pct = np.clip(ref_pct, 1e-4, None)
    cur_pct = np.clip(cur_pct, 1e-4, None)

    return float(
        np.sum(
            (cur_pct - ref_pct)
            * np.log(cur_pct / ref_pct)
        )
    )


# Categorical Population Stability Index
def psi_categorical(
    ref: pd.Series,
    cur: pd.Series,
) -> float:

    ref = ref.dropna()
    cur = cur.dropna()

    cats = sorted(set(ref) | set(cur))

    ref_pct = (
        ref.value_counts(normalize=True)
        .reindex(cats, fill_value=0)
        .to_numpy()
    )

    cur_pct = (
        cur.value_counts(normalize=True)
        .reindex(cats, fill_value=0)
        .to_numpy()
    )

    ref_pct = np.clip(ref_pct, 1e-4, None)
    cur_pct = np.clip(cur_pct, 1e-4, None)

    return float(
        np.sum(
            (cur_pct - ref_pct)
            * np.log(cur_pct / ref_pct)
        )
    )


# Determine feature drift status
def status_of(
    psi_value: float,
    p_value: float,
) -> str:

    if psi_value >= PSI_DRIFT:
        return "DRIFT"

    if psi_value >= PSI_WARN or p_value < P_VALUE:
        return "WASPADA"

    return "AMAN"


# Read CSV or JSONL API logs
def read_current(path: Path) -> pd.DataFrame:

    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)

    raw = path.read_bytes()

    # Support PowerShell UTF-16 and UTF-8 logs
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = raw.decode("utf-16")
    else:
        text = raw.decode("utf-8-sig", "replace")

    rows = []

    for line in text.splitlines():

        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue

        if not isinstance(entry, dict):
            continue

        if (
            entry.get("event") == "prediction"
            and isinstance(entry.get("features"), dict)
        ):
            rows.append(entry["features"])

    if not rows:
        raise SystemExit(
            f"Tidak ada log prediction di {path}"
        )

    return pd.DataFrame(rows)


# Evaluate current champion model
def model_check(cur: pd.DataFrame) -> None:

    import mlflow

    from src.registry import (
        alias_version,
        get_client,
        version_mae,
    )

    # Load MLflow configuration
    cfg = load_config()
    client = get_client(cfg)

    version = alias_version(
        client,
        cfg.model_name,
        "champion",
    )

    if version is None:
        print("[WARNING] Belum ada model @champion")
        return

    # Remove missing feature or target values
    valid = cur[FEATURES + [TARGET]].dropna().copy()

    if valid.empty:
        print("[WARNING] Tidak ada data valid untuk evaluasi")
        return

    # Load registered champion model
    model = mlflow.pyfunc.load_model(
        f"models:/{cfg.model_name}/{version}"
    )

    # Generate predictions
    predictions = np.asarray(
        model.predict(valid[FEATURES]),
        dtype=float,
    ).reshape(-1)

    actual = valid[TARGET].to_numpy(dtype=float)

    if len(predictions) != len(actual):
        raise ValueError(
            "Jumlah prediksi dan target tidak sama"
        )

    # Calculate MAE on current data
    mae_now = float(
        np.mean(
            np.abs(predictions - actual)
        )
    )

    # Retrieve original test MAE
    mae_ref = version_mae(
        client,
        cfg.model_name,
        version,
    )

    print("\n" + "=" * 78)
    print("MODEL PERFORMANCE MONITORING")
    print("=" * 78)

    print(f"Model name      : {cfg.model_name}")
    print(f"Model version   : {version}")
    print(f"Model alias     : champion")
    print(f"Evaluation rows : {len(valid)}")
    print(f"Test MAE        : {format_usd(mae_ref)}")
    print(f"Current MAE     : {format_usd(mae_now)}")

    if mae_ref > 0:
        ratio = mae_now / mae_ref
        change = (ratio - 1) * 100

        print(f"MAE ratio       : {ratio:.2f}x")
        print(f"MAE change      : {change:+.2f}%")

    print("=" * 78)


def main() -> int:

    # Command-line arguments
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    ap.add_argument(
        "--reference",
        default="data/train.csv",
    )

    ap.add_argument(
        "--current",
        required=True,
        help="CSV data produksi atau file log JSONL",
    )

    ap.add_argument(
        "--no-model",
        action="store_true",
        help="lewati evaluasi MAE melalui MLflow",
    )

    args = ap.parse_args()

    reference_path = Path(args.reference)
    current_path = Path(args.current)

    # Validate file availability
    if not reference_path.exists():
        print(f"[GAGAL] File tidak ditemukan: {reference_path}")
        return 1

    if not current_path.exists():
        print(f"[GAGAL] File tidak ditemukan: {current_path}")
        return 1

    # Load datasets
    ref = pd.read_csv(reference_path)
    cur = read_current(current_path)

    # Validate required features
    for name, df in [
        ("Reference", ref),
        ("Current", cur),
    ]:

        missing = [
            col for col in FEATURES
            if col not in df.columns
        ]

        if missing:
            print(
                f"[GAGAL] {name}: "
                f"kolom tidak ditemukan {missing}"
            )
            return 1

    print("\n" + "=" * 90)
    print("HOUSE PRICES - DATA DRIFT REPORT")
    print("=" * 90)

    print(f"Reference : {args.reference}")
    print(f"Rows      : {len(ref)}")
    print(f"Current   : {args.current}")
    print(f"Rows      : {len(cur)}")

    print("\n" + "-" * 90)

    print(
        f"{'Feature':<20}"
        f"{'Reference -> Current':<32}"
        f"{'p-value':>10}"
        f"{'PSI':>10}"
        f"  Status"
    )

    print("-" * 90)

    n_drift = 0
    n_warn = 0
    n_safe = 0
    n_skipped = 0

    # Calculate feature drift
    for col in FEATURES:

        ref_col = ref[col].dropna()
        cur_col = cur[col].dropna()

        if ref_col.empty or cur_col.empty:
            print(f"{col:<20} Data tidak valid")
            n_skipped += 1
            continue

        # Numerical feature
        if col in NUMERIC_FEATURES:

            p_value = ks_2samp(
                ref_col,
                cur_col,
            ).pvalue

            value = psi(
                ref_col,
                cur_col,
            )

            ref_mean = ref_col.mean()
            cur_mean = cur_col.mean()

            if ref_mean != 0:
                change = (
                    cur_mean / ref_mean - 1
                ) * 100

                shift = (
                    f"{ref_mean:.1f} -> "
                    f"{cur_mean:.1f} "
                    f"({change:+.0f}%)"
                )
            else:
                shift = (
                    f"{ref_mean:.1f} -> {cur_mean:.1f}"
                )

        # Categorical feature
        else:

            table = pd.crosstab(
                np.r_[
                    np.zeros(len(ref_col)),
                    np.ones(len(cur_col)),
                ],
                np.r_[
                    ref_col.to_numpy(),
                    cur_col.to_numpy(),
                ],
            )

            if table.shape[1] < 2:
                p_value = 1.0
            else:
                p_value = chi2_contingency(
                    table
                ).pvalue

            value = psi_categorical(
                ref_col,
                cur_col,
            )

            shift = "Neighborhood distribution"

        # Determine drift status
        status = status_of(
            value,
            p_value,
        )

        n_drift += status == "DRIFT"
        n_warn += status == "WASPADA"
        n_safe += status == "AMAN"

        print(
            f"{col:<20}"
            f"{shift:<32}"
            f"{p_value:>10.2g}"
            f"{value:>10.3f}"
            f"  {status}"
        )

    print("-" * 90)

    # Drift detection summary
    print("\nDRIFT SUMMARY")

    print(f"Total features : {len(FEATURES)}")
    print(f"AMAN           : {n_safe}")
    print(f"WASPADA        : {n_warn}")
    print(f"DRIFT          : {n_drift}")
    print(f"Skipped        : {n_skipped}")

    if n_drift:
        print(
            "[ALERT] Data drift detected. "
            "Review model performance."
        )
    elif n_skipped:
        print("[WARNING] Drift check incomplete.")
    else:
        print("[OK] No significant PSI drift detected.")

    # Evaluate model when actual labels are available
    if TARGET in cur.columns and not args.no_model:

        try:
            model_check(cur)

        except Exception as err:
            print(
                f"[WARNING] MAE check skipped: "
                f"{err.__class__.__name__}: {err}"
            )

    elif TARGET not in cur.columns:
        print(
            "\n[INFO] MAE check skipped: "
            "actual SalePrice is unavailable."
        )

    return 1 if n_drift or n_skipped else 0


if __name__ == "__main__":
    sys.exit(main())
