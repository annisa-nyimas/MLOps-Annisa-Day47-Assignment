
# House Price Prediction — End-to-End MLOps Pipeline

**Author:** Annisa  
**Program:** Dibimbing Data Science & Machine Learning Batch 43  
**Assignment:** Day 47 — MLOps, Model Deployment and Monitoring

---

## 1. Project Overview

This project implements an end-to-end Machine Learning
Operations (MLOps) pipeline for house price prediction.

The system covers model training, experiment tracking,
model registration, quality gate validation, API deployment,
model promotion and rollback, production traffic simulation,
data drift detection, performance monitoring, and automated
alerting.

The objective is to demonstrate how machine learning models
can be deployed, monitored, and managed throughout their
operational lifecycle.

## 2. Dataset

Dataset: House Prices - Advanced Regression Techniques

Source:
https://www.kaggle.com/c/house-prices-advanced-regression-techniques

The dataset contains residential property information
from Ames, Iowa, United States.

### Input Features

| Feature | Description |
|---|---|
| LotArea | Lot area in square feet |
| GrLivArea | Above-ground living area in square feet |
| BedroomAbvGr | Number of above-ground bedrooms |
| FullBath | Number of full bathrooms |
| OverallQual | Overall material and finish quality |
| YearBuilt | Original construction year |
| Neighborhood | Physical location within Ames |

### Target Variable

- SalePrice
- Currency: USD
- Machine Learning Task: Regression

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.11 | Programming language |
| Pandas | Data processing |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning |
| SciPy | Statistical drift detection |
| MLflow | Experiment tracking and model registry |
| FastAPI | Model serving and REST API |
| Pydantic | Input validation |
| Docker | Containerization |
| Docker Compose | Multi-container orchestration |
| Prometheus | Metrics collection and alerting |
| Grafana | Monitoring dashboard |

## 4. System Architecture

```mermaid
flowchart TD
    A[Kaggle House Prices Dataset] --> B[Data Preparation]
    B --> C[Model Training]
    C --> D[Model Evaluation]
    D --> E[Quality Gate]
    C --> F[MLflow Tracking]
    E --> G[MLflow Model Registry]
    G --> H[Champion Model]
    H --> I[FastAPI]
    J[Traffic Simulation] --> I
    I --> K[Prometheus Metrics]
    K --> L[Grafana Dashboard]
    K --> M[Automated Alerting]
    B --> N[Simulated Production Data]
    N --> O[Drift Detection]
    O --> P[Performance Monitoring]
    H --> P
```

## 5. Project Structure

```text
assignment-annisa/
├── app/
│   ├── main.py
│   ├── schemas.py
│   ├── metrics.py
│   ├── model_loader.py
│   └── logging_config.py
├── data/
│   ├── train.csv
│   ├── data_description.txt
│   ├── live_normal.csv
│   └── live_drift.csv
├── logs/
├── monitoring/
│   ├── grafana/
│   └── prometheus/
│       ├── prometheus.yml
│       └── alerts.yml
├── notebooks/
│   └── 01_data_understanding.ipynb
├── scripts/
│   ├── promote.py
│   ├── rollback.py
│   ├── traffic.py
│   ├── drift_report.py
│   └── smoke_test.py
├── src/
│   ├── config.py
│   ├── data.py
│   ├── train.py
│   ├── evaluate.py
│   └── registry.py
├── config.yaml
├── docker-compose.yml
├── Dockerfile
├── make_dataset.py
├── requirements.txt
└── README.md
```

## 6. Model Training and Evaluation

Three model versions were registered and evaluated using
Mean Absolute Error (MAE).

| Model Version | Test MAE (USD) | Final Alias |
|---|---:|---|
| V1 | $21,445.01 | Champion |
| V2 | $21,451.88 | Previous |
| V3 | $29,655.58 | Challenger |

Model V1 achieved the lowest recorded test MAE and was
selected as the final champion model.

### Quality Gate

The promotion mechanism compares the candidate model's
MAE against the current champion.

Results:

- V2 was rejected because its MAE was slightly higher.
- V3 was rejected because its MAE was substantially higher.
- V1 remained the best-performing registered model.

## 7. MLflow Tracking and Model Registry

MLflow is used to manage model experiments, evaluation
metrics, model versions, and registered model aliases.

Registered model:

```text
house-price-by-icak
```

Final model aliases:

- Champion: Version 1
- Previous: Version 2
- Challenger: Version 3

MLflow dashboard:

http://localhost:5001

## 8. Model Promotion and Rollback

A controlled forced promotion was performed to demonstrate
model lifecycle management.

Workflow:

```text
Champion V1
    |
    | Controlled Force Promotion
    v
Champion V2
    |
    | Rollback
    v
Champion V1
```

Both promotion and rollback were successfully verified
through the FastAPI health endpoint.

The forced promotion was performed for testing purposes
only. It did not indicate that V2 outperformed V1.

## 9. Docker Deployment

The application uses Docker Compose to manage four services.

| Service | Host Port |
|---|---:|
| FastAPI | 8000 |
| MLflow | 5001 |
| Prometheus | 9090 |
| Grafana | 3000 |

All four services were successfully deployed and verified
in the local environment.

## 10. FastAPI Model Serving

API documentation:

http://localhost:8000/docs

Health endpoint:

http://localhost:8000/health

Prediction endpoint:

```text
POST /predict
```

Example request:

```json
{
  "LotArea": 8450,
  "GrLivArea": 1710,
  "BedroomAbvGr": 3,
  "FullBath": 2,
  "OverallQual": 7,
  "YearBuilt": 2003,
  "Neighborhood": "CollgCr"
}
```

The API validates incoming requests and returns house price
predictions using the active champion model.

## 11. Traffic Simulation

Three traffic scenarios were evaluated.

| Scenario | Requests | HTTP 200 | HTTP 422 | P95 Latency |
|---|---:|---:|---:|---:|
| Normal | 100 | 100 | 0 | 54.6 ms |
| Invalid Input | 300 | 287 | 13 | 71.8 ms |
| Drift | 600 | 600 | 0 | 61.5 ms |

Results:

- Normal traffic achieved a 100% success rate.
- Invalid traffic demonstrated successful input validation.
- Drift traffic achieved a 100% request success rate.
- No HTTP 500 errors were observed in these runs.

HTTP 422 responses were intentionally generated to test
input validation.

Successful API requests do not necessarily indicate
accurate model predictions.

## 12. Data Drift Detection

Production data was simulated using two scenarios:

- Normal data
- Drift data

The simulation samples the original Kaggle dataset.
The drift scenario introduces changes to selected input
features and simulated house prices.

Drift detection methods:

- Kolmogorov-Smirnov Test
- Chi-Square Test
- Population Stability Index (PSI)

### PSI Thresholds

| PSI | Status |
|---|---|
| Below 0.10 | Safe, unless p-value indicates a warning |
| 0.10 to below 0.25 | Warning |
| 0.25 or higher | Drift |

### Drift Detection Results

| Status | Normal Data | Drift Data |
|---|---:|---:|
| Safe | 7 | 4 |
| Warning | 0 | 0 |
| Drift | 0 | 3 |
| Skipped | 0 | 0 |

The system successfully distinguished normal data from
simulated drift data.

## 13. Model Performance Monitoring

The champion model was evaluated on simulated production
data to monitor changes in prediction error.

| Evaluation | Result |
|---|---:|
| Original Test MAE | $21,445.01 |
| Simulated Drift MAE | $36,159.66 |
| MAE Ratio | 1.69x |
| MAE Increase | 68.62% |

The experiment demonstrates how changes in input
distributions and simulated target values can affect
model performance.

The normal simulation produced a lower MAE, but this
should not be interpreted as improved generalization,
because simulated samples were drawn from the original
training dataset.

## 14. Prometheus Monitoring

Prometheus collects application metrics from the FastAPI
metrics endpoint.

Metrics endpoint:

http://localhost:8000/metrics

Prometheus target:

http://localhost:9090/targets

Monitored metrics:

- API request count
- Prediction count
- HTTP response status
- Request latency
- Predicted house prices in USD
- GrLivArea input distribution
- Active model version

The API monitoring target was successfully verified
with status UP.

## 15. Grafana Dashboard

Grafana dashboard:

http://localhost:3000

The monitoring dashboard contains nine panels:

1. Active champion model
2. Total successful predictions
3. Server error rate
4. P95 prediction latency
5. Request rate by HTTP status
6. P50 and P95 latency
7. Mean and median predicted house prices
8. GrLivArea drift monitoring
9. Prediction rate by model version

All nine dashboard panels were successfully verified.

## 16. Automated Alerting

Three Prometheus alert rules were configured.

| Alert | Condition |
|---|---|
| ErrorRateTinggi | Server error rate above 5% for 1 minute |
| LatencyP95Lambat | P95 latency above 500 ms for 2 minutes |
| DriftGrLivArea | Mean GrLivArea above 1818.56 sqft for 30 seconds |

### Drift Alert Results

| Parameter | Value |
|---|---:|
| Dataset Baseline | 1515.46 sqft |
| Alert Threshold | 1818.56 sqft |
| Observed Value | 1925.32 sqft |
| Alert Status | FIRING |
| Severity | Ticket |

The drift alert successfully transitioned through:

```text
INACTIVE -> PENDING -> FIRING
```

The threshold of 20% above the dataset baseline was
selected for this controlled monitoring demonstration.

It is not a validated production threshold.

## 17. Final Smoke Test

The final API smoke test verified:

1. API health
2. Model availability
3. Expected model version
4. Valid prediction request
5. Prediction model version
6. Invalid numerical input
7. Invalid categorical input
8. Missing required feature
9. Prometheus metrics availability

### Final Results

```text
Total Tests : 9
Passed      : 9
Failed      : 0

SMOKE TEST LULUS
```

All nine final smoke tests passed successfully.

## 18. How to Run

### Step 1 - Create Virtual Environment

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### Step 2 - Install Dependencies

```powershell
pip install -r requirements.txt
```

### Step 3 - Start MLflow

```powershell
docker compose up -d mlflow
```

### Step 4 - Configure MLflow

```powershell
$env:MLFLOW_TRACKING_URI="http://localhost:5001"
```

### Step 5 - Prepare Dataset

Download the original train.csv from Kaggle and place
it inside the data directory.

Use the training configuration and registered model
settings defined in config.yaml.

### Step 6 - Train and Register Models

```powershell
python -m src.train
```

For a fresh installation, ensure that a model has been
registered and assigned the champion alias before
starting the API.

### Step 7 - Start All Services

```powershell
docker compose up -d --build
docker compose ps
```

### Step 8 - Generate Simulation Datasets

```powershell
python make_dataset.py --scenario live --n 500 --out data/live_normal.csv

python make_dataset.py --scenario drift --n 500 --out data/live_drift.csv
```

### Step 9 - Run Traffic Simulation

Normal traffic:

```powershell
python -m scripts.traffic --scenario live --n 100 --rate 5
```

Invalid traffic:

```powershell
python -m scripts.traffic --scenario live --n 300 --rate 5 --invalid 0.05
```

Drift traffic:

```powershell
python -m scripts.traffic --scenario drift --n 600 --rate 5
```

### Step 10 - Run Drift Detection

```powershell
python -m scripts.drift_report --current data/live_normal.csv

python -m scripts.drift_report --current data/live_drift.csv
```

An exit code of 1 is expected when significant drift is
detected.

### Step 11 - Final Smoke Test

```powershell
python -m scripts.smoke_test --url http://localhost:8000 --expect-version 1
```

The expected version should match the champion model
registered in the current environment.

### Step 12 - Stop Services

```powershell
docker compose stop
```

Restart existing services:

```powershell
docker compose up -d
```

## 19. Project Results

| Component | Result |
|---|---|
| Model Training | Successful |
| Model Evaluation | Successful |
| MLflow Tracking | Successful |
| Model Registry | Successful |
| Quality Gate | Successful |
| Model Promotion | Successful |
| Model Rollback | Successful |
| FastAPI Deployment | Successful |
| Docker Deployment | Successful |
| Traffic Simulation | Successful |
| Data Drift Detection | Successful |
| Performance Monitoring | Successful |
| Prometheus Integration | Successful |
| Grafana Dashboard | Successful |
| Automated Drift Alert | FIRING verified |
| Final Smoke Test | 9/9 Passed |

## 20. Limitations and Future Improvements

- Simulated production data is sampled from the original
  dataset rather than independent real-world traffic.
- The deployment was tested in a local Docker environment.
- Drift thresholds require further validation before
  production use.
- Future improvements could include CI/CD automation,
  independent production datasets, automated retraining,
  and cloud deployment.

## 21. Conclusion

This project demonstrates an end-to-end MLOps workflow
covering model development, version management,
deployment, monitoring, drift detection, and alerting.

The final champion model was successfully deployed
through FastAPI, monitored using Prometheus and Grafana,
and validated through nine successful smoke tests.

## Acknowledgements

Dibimbing Data Science & Machine Learning Batch 43

Day 47 - MLOps Assignment

Dataset provided by Kaggle:
House Prices - Advanced Regression Techniques
