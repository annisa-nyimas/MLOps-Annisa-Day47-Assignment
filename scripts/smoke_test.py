
"""
scripts/smoke_test.py - House Prices Kaggle API Smoke Test

Verify API health, model version, prediction,
input validation, and Prometheus metrics.

Usage:
    python scripts/smoke_test.py
    python scripts/smoke_test.py --url http://localhost:8000 --expect-version 1
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

import requests


# Valid sample based on Kaggle House Prices
SAMPLE = {
    "LotArea": 8450,
    "GrLivArea": 1710,
    "BedroomAbvGr": 3,
    "FullBath": 2,
    "OverallQual": 7,
    "YearBuilt": 2003,
    "Neighborhood": "CollgCr",
}


def main() -> int:

    # Command-line arguments
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--url",
        default=os.getenv(
            "API_URL",
            "http://localhost:8000",
        ),
    )

    ap.add_argument(
        "--expect-version",
        help="versi model yang seharusnya dilayani",
    )

    ap.add_argument(
        "--wait",
        type=int,
        default=30,
        help="tunggu API siap (detik)",
    )

    args = ap.parse_args()
    url = args.url.rstrip("/")

    failures = []
    passed = []

    # Record test results
    def check(
        name: str,
        ok: bool,
        info: str = "",
    ) -> None:

        print(f"[{'OK' if ok else 'GAGAL'}] {name} {info}")

        if ok:
            passed.append(name)
        else:
            failures.append(name)

    print("=" * 65)
    print("HOUSE PRICES KAGGLE - FINAL SMOKE TEST")
    print("=" * 65)
    print(f"API URL: {url}\n")

    # Wait until API is available
    deadline = time.time() + args.wait

    while True:

        try:
            health = requests.get(
                f"{url}/health",
                timeout=5,
            )
            break

        except requests.RequestException:

            if time.time() > deadline:
                print(f"[GAGAL] API tidak bisa dihubungi di {url}")
                return 1

            time.sleep(2)

    # TEST 1 - API health
    body = health.json()

    check(
        "GET /health -> 200",
        health.status_code == 200
        and body.get("status") == "ok",
    )

    # TEST 2 - Model availability
    check(
        "Model berhasil dimuat",
        body.get("model_version") is not None
        and body.get("detail") is None,
        f"(version={body.get('model_version')})",
    )

    # TEST 3 - Expected model version
    if args.expect_version:

        check(
            f"API melayani v{args.expect_version}",
            str(body.get("model_version"))
            == str(args.expect_version),
        )

    # TEST 4 - Valid prediction
    r = requests.post(
        f"{url}/predict",
        json=SAMPLE,
        timeout=10,
    )

    prediction = None
    prediction_version = None

    if r.status_code == 200:

        result = r.json()

        prediction = result.get("harga_prediksi")
        prediction_version = result.get("model_version")

    # Validate prediction in USD
    valid_price = (
        isinstance(prediction, (int, float))
        and not isinstance(prediction, bool)
        and math.isfinite(prediction)
        and 0 < prediction < 10_000_000
    )

    check(
        "POST /predict valid -> 200",
        r.status_code == 200 and valid_price,
        (
            f"-> {r.status_code}, "
            f"harga=${prediction:,.2f}"
            if valid_price
            else f"-> {r.status_code} {r.text[:150]}"
        ),
    )

    # TEST 5 - Prediction model version
    if args.expect_version:

        check(
            "Prediction menggunakan versi model yang benar",
            str(prediction_version)
            == str(args.expect_version),
        )

    # TEST 6 - Invalid numerical input
    bad = dict(SAMPLE, LotArea=-100)

    r = requests.post(
        f"{url}/predict",
        json=bad,
        timeout=10,
    )

    check(
        "POST /predict LotArea negatif -> 422",
        r.status_code == 422,
        f"-> {r.status_code}",
    )

    # TEST 7 - Invalid neighborhood
    bad = dict(
        SAMPLE,
        Neighborhood="UnknownNeighborhood",
    )

    r = requests.post(
        f"{url}/predict",
        json=bad,
        timeout=10,
    )

    check(
        "POST /predict Neighborhood tidak dikenal -> 422",
        r.status_code == 422,
        f"-> {r.status_code}",
    )

    # TEST 8 - Missing required feature
    bad = SAMPLE.copy()
    bad.pop("GrLivArea")

    r = requests.post(
        f"{url}/predict",
        json=bad,
        timeout=10,
    )

    check(
        "POST /predict missing GrLivArea -> 422",
        r.status_code == 422,
        f"-> {r.status_code}",
    )

    # TEST 9 - Prometheus metrics
    m = requests.get(
        f"{url}/metrics",
        timeout=10,
    )

    required_metrics = [
        "predictions_total",
        "api_requests_total",
        "api_request_latency_seconds",
        "predicted_price_usd",
        "input_gr_liv_area_sqft",
        "model_version_info",
    ]

    missing_metrics = [
        metric for metric in required_metrics
        if metric not in m.text
    ]

    check(
        "GET /metrics berisi seluruh metric monitoring",
        m.status_code == 200 and not missing_metrics,
        (
            "-> lengkap"
            if not missing_metrics
            else f"-> missing: {missing_metrics}"
        ),
    )

    # Final smoke test summary
    print("\n" + "=" * 65)
    print("FINAL SMOKE TEST RESULT")
    print("=" * 65)

    print(f"Total tests : {len(passed) + len(failures)}")
    print(f"Passed      : {len(passed)}")
    print(f"Failed      : {len(failures)}")

    if failures:

        print("\nSMOKE TEST GAGAL")

        for failure in failures:
            print(f" - {failure}")

    else:

        print("\nSMOKE TEST LULUS")

    print("=" * 65)

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
