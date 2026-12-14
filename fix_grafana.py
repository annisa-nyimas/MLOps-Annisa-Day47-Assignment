"""Update the existing Day 47 Grafana dashboard using the local Kaggle CSV."""
import json
import shutil
from pathlib import Path
import pandas as pd

root = Path.cwd()
path = root / 'monitoring/grafana/dashboards/harga-rumah.json'
source = root / 'data/train.csv'
base = float(pd.read_csv(source, usecols=['GrLivArea'])['GrLivArea'].mean())
if not 0 < base < float('inf'):
    raise ValueError('Invalid GrLivArea baseline')
threshold = base * 1.20
with path.open(encoding='utf-8-sig') as f:
    dashboard = json.load(f)
p = {panel['id']: panel for panel in dashboard['panels']}
# Validate required panel IDs before writing.
assert all(i in p for i in (4, 7, 8))
p[4]['title'] = 'Latency p95 /predict (5 menit)'
p[4]['description'] = 'Estimasi p95 dari histogram selama 5 menit. Tidak ada nilai jika tidak ada request.'
p[4]['targets'][0]['expr'] = 'histogram_quantile(0.95, sum by (le) (rate(api_request_latency_seconds_bucket{endpoint="/predict"}[5m]))) * 1000'
p[7]['title'] = 'Harga prediksi (USD): rata-rata & median'
p[7]['targets'][0]['expr'] = 'sum(rate(predicted_price_usd_sum[1m])) / sum(rate(predicted_price_usd_count[1m]))'
p[7]['targets'][1]['expr'] = 'histogram_quantile(0.5, sum by (le) (rate(predicted_price_usd_bucket[1m])))'
p[7]['fieldConfig']['defaults']['unit'] = 'currencyUSD'
p[8]['title'] = 'Drift watch: rata-rata GrLivArea (ft²)'
p[8]['description'] = f'Referensi train.csv: {base:.2f} ft². Garis merah: {threshold:.2f} ft² (+20%, ambang visual simulasi, bukan aturan alert Prometheus).'
p[8]['targets'][0]['expr'] = 'sum(rate(input_gr_liv_area_sqft_sum[1m])) / sum(rate(input_gr_liv_area_sqft_count[1m]))'
p[8]['targets'][1]['expr'] = f'vector({base:.6f})'
p[8]['targets'][1]['legendFormat'] = f'Rata-rata train.csv ({base:.1f} ft²)'
p[8]['fieldConfig']['defaults']['unit'] = 'suffix: ft²'
p[8]['fieldConfig']['defaults']['thresholds']['steps'] = [{'color':'green','value':None},{'color':'red','value':round(threshold,2)}]
# Keep backup outside provisioned dashboard directory.
backup = root / 'harga-rumah.original.json.bak'
if not backup.exists():
    shutil.copy2(path, backup)
with path.open('w',encoding='utf-8') as f:
    json.dump(dashboard,f,ensure_ascii=False,indent=2)
    f.write('\n')
print(f'[OK] Dashboard updated: {path}')
print(f'Baseline GrLivArea: {base:.2f} ft²')
print(f'Visual threshold (+20%): {threshold:.2f} ft²')
print(f'Backup: {backup}')
