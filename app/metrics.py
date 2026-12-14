
"""app/metrics.py — metrik Prometheus. /metrics cuma teks; Prometheus yang datang membacanya (pull)."""
from prometheus_client import Counter, Gauge, Histogram

# COUNTER: hanya naik. Dipakai sebagai laju (request/detik) dan error rate.
REQUESTS = Counter(
    "api_requests_total", "Jumlah request HTTP", ["endpoint", "status"]
)
PREDICTIONS = Counter(
    "predictions_total", "Jumlah prediksi sukses", ["model_version"]
)

# HISTOGRAM: sebaran nilai -> persentil (p50, p95), bukan cuma rata-rata.
LATENCY = Histogram(
    "api_request_latency_seconds",
    "Latency request HTTP (detik)",
    ["endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0, 2.5),
)
PREDICTED_PRICE = Histogram(
    "predicted_price_usd",
    "Sebaran harga hasil prediksi (USD)",
    buckets=(50000, 100000, 150000, 200000, 250000, 300000, 500000, 800000),
)
FEATURE_GRLIVAREA = Histogram(
    "input_gr_liv_area_sqft",
    "Sebaran fitur GrLivArea di request (untuk memantau drift)",
    buckets=(500, 1000, 1500, 2000, 2500, 3000, 4000, 5000, 6000),
)

# GAUGE: nilai saat ini, bisa naik-turun. Di sini: versi model yang sedang melayani (=1).
MODEL_INFO = Gauge(
    "model_version_info", "Versi model yang sedang melayani (nilai selalu 1)", ["version"]
)

# Buat seri /predict sejak awal (nilai 0) supaya grafik error rate menunjukkan 0, bukan "No data".
for _status in ("200", "422", "500", "503"):
    REQUESTS.labels(endpoint="/predict", status=_status)
