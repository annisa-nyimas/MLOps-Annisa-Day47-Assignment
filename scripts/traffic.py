
"""
scripts/traffic.py - House Prices Kaggle Traffic Simulation

Send simulated production traffic to FastAPI
for Prometheus and Grafana monitoring.

Usage:
    python scripts/traffic.py --scenario live --n 300
    python scripts/traffic.py --scenario drift --n 600 --rate 5
    python scripts/traffic.py --scenario live --invalid 0.05
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import requests


# Project directory
ROOT = Path(__file__).resolve().parents[1]

# Simulation datasets
FILES = {
    "live": ROOT / "data" / "live_normal.csv",
    "drift": ROOT / "data" / "live_drift.csv",
}

# Kaggle House Prices features
FEATURES = [
    "LotArea",
    "GrLivArea",
    "BedroomAbvGr",
    "FullBath",
    "OverallQual",
    "YearBuilt",
    "Neighborhood",
]


def main() -> int:

    # Command-line arguments
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    ap.add_argument(
        "--scenario",
        choices=["live", "drift"],
        default="live",
    )

    ap.add_argument(
        "--n",
        type=int,
        default=300,
        help="jumlah request",
    )

    ap.add_argument(
        "--rate",
        type=float,
        default=20,
        help="request per detik",
    )

    ap.add_argument(
        "--invalid",
        type=float,
        default=0.0,
        help="proporsi request rusak (0-1)",
    )

    ap.add_argument(
        "--url",
        default=os.getenv(
            "API_URL",
            "http://localhost:8000",
        ),
    )

    args = ap.parse_args()

    # Validate arguments
    if args.n <= 0:
        ap.error("--n harus lebih dari 0")

    if args.rate <= 0:
        ap.error("--rate harus lebih dari 0")

    if not 0 <= args.invalid <= 1:
        ap.error("--invalid harus berada antara 0 dan 1")

    # Load simulation dataset
    path = FILES[args.scenario]

    if not path.exists():
        print(f"[GAGAL] Dataset tidak ditemukan: {path}")
        print(
            f"python make_dataset.py "
            f"--scenario {args.scenario} --n 500 "
            f"--out {path.relative_to(ROOT)}"
        )
        return 1

    df = pd.read_csv(path)

    # Validate dataset columns
    missing_columns = [
        col for col in FEATURES
        if col not in df.columns
    ]

    if missing_columns:
        print(f"[GAGAL] Kolom tidak ditemukan: {missing_columns}")
        return 1

    rows = (
        df[FEATURES]
        .dropna()
        .to_dict(orient="records")
    )

    if not rows:
        print("[GAGAL] Dataset tidak memiliki data valid")
        return 1

    # Initialize traffic simulation
    rng = random.Random(47)
    session = requests.Session()

    status = Counter()
    versions = Counter()
    latencies = []

    api_url = args.url.rstrip("/")

    print(f"Scenario     : {args.scenario}")
    print(f"Requests     : {args.n}")
    print(f"Rate         : {args.rate} requests/sec")
    print(f"Invalid      : {args.invalid:.0%}")
    print(f"API endpoint : {api_url}/predict")
    print("-" * 60)

    # Send prediction requests
    for i in range(1, args.n + 1):

        payload = {
            k: (v.item() if hasattr(v, "item") else v)
            for k, v in rng.choice(rows).items()
        }

        # Generate invalid requests for validation testing
        if rng.random() < args.invalid:
            payload["LotArea"] = -100

        # Measure request latency
        t0 = time.perf_counter()

        try:
            r = session.post(
                f"{api_url}/predict",
                json=payload,
                timeout=10,
            )

            status[r.status_code] += 1

            if r.status_code == 200:
                result = r.json()
                versions[result["model_version"]] += 1

        except requests.RequestException:
            status["koneksi gagal"] += 1

        elapsed = time.perf_counter() - t0
        latencies.append(elapsed * 1000)

        # Display progress
        if i % 100 == 0 or i == args.n:
            print(f"  {i}/{args.n} request terkirim")

        # Control request rate
        time.sleep(
            max(0.0, 1 / args.rate - elapsed)
        )

    session.close()

    # Calculate P95 client latency
    latencies.sort()

    p95 = latencies[
        int(0.95 * (len(latencies) - 1))
    ]

    success = status.get(200, 0)
    success_rate = success / args.n * 100

    # Traffic simulation summary
    print("\n" + "=" * 60)
    print("TRAFFIC SIMULATION RESULT")
    print("=" * 60)

    print(f"Scenario       : {args.scenario}")
    print(f"Total requests : {args.n}")
    print(f"HTTP status    : {dict(status)}")
    print(f"Model versions : {dict(versions)}")
    print(f"Success rate   : {success_rate:.2f}%")
    print(f"P95 latency    : {p95:.1f} ms")

    print("=" * 60)

    return 0 if success > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
