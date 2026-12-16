# FraudGuard — Credit Card Fraud Detection System

FraudGuard is a machine-learning-based credit card fraud detection application that combines data science, model experimentation, a FastAPI backend, PostgreSQL persistence, and an interactive React frontend.

The project explores machine learning and deep learning approaches for detecting fraudulent transactions in a highly imbalanced dataset. It also provides a REST API and dashboard for submitting transactions, viewing prediction results, and exploring model evaluation.

> **Project type:** Academic / Research / Demonstration  
> **Backend:** FastAPI  
> **Frontend:** React + TypeScript + Vite  
> **Database:** PostgreSQL  
> **Current inference model:** XGBoost (`xgboost-v1`)

---

## Table of Contents

- [Project Overview](#project-overview)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Technology Stack](#technology-stack)
- [Dataset](#dataset)
- [Data Preprocessing and Feature Engineering](#data-preprocessing-and-feature-engineering)
- [Model Development](#model-development)
- [Model Evaluation](#model-evaluation)
- [Backend Documentation](#backend-documentation)
- [API Reference](#api-reference)
- [Database](#database)
- [Frontend Documentation](#frontend-documentation)
- [Project Structure](#project-structure)
- [Limitations and Responsible Use](#limitations-and-responsible-use)
- [Future Improvements](#future-improvements)

---

## Project Overview

Credit card fraud detection is a challenging classification problem because fraudulent transactions represent a very small proportion of overall transactions.

FraudGuard investigates this problem using classical machine learning and neural-network-based approaches.

The project consists of three major components:

1. **Machine Learning Pipeline:** Data cleaning, exploratory data analysis, feature engineering, model training, threshold optimization, and evaluation.
2. **Backend API:** A FastAPI application that performs model inference and stores prediction records in PostgreSQL.
3. **Frontend Application:** A React dashboard for live predictions, transaction history, model research, and project information.

The current deployed inference integration uses the selected XGBoost model.

---

## Key Features

### Machine Learning and Research

- Exploratory data analysis.
- Handling of highly imbalanced classification data.
- Feature engineering and data preparation.
- Classical machine learning experiments.
- Deep learning experiments using PyTorch.
- Precision-recall and ROC evaluation.
- Decision-threshold optimization.
- Confusion matrix analysis.
- Model performance visualization.

### Backend

- REST API built using FastAPI.
- Single transaction prediction.
- Batch transaction prediction.
- PostgreSQL persistence.
- Prediction history and filtering.
- Individual prediction retrieval.
- Health-check endpoint.
- SQLAlchemy ORM and Alembic migration support.

### Frontend

- Interactive overview dashboard.
- Live fraud prediction interface.
- Transaction history and filtering.
- Model research and evaluation visualizations.
- Project information and methodology.
- API integration using Axios.

---

## System Architecture

```mermaid
flowchart TD
    A[React + TypeScript Frontend] --> B[FastAPI REST API]
    B --> C[Prediction Service]
    C --> D[XGBoost Model]
    C --> E[Risk Classification]
    C --> F[Prediction Repository]
    F --> G[(PostgreSQL Database)]
    B --> H[Health Check]
    I[Offline ML Research Pipeline] --> J[Model Training and Evaluation]
    J --> D
```

The research pipeline is used to train and evaluate candidate models. The selected XGBoost model is integrated into the backend inference service.

The frontend communicates with the backend through REST API endpoints. Prediction records are persisted in PostgreSQL and can subsequently be retrieved through the history endpoints.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming language | Python 3.12 |
| Data analysis | NumPy, Pandas, SciPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine learning | Scikit-learn, XGBoost |
| Deep learning | PyTorch |
| Backend | FastAPI |
| Data validation | Pydantic, Pydantic Settings |
| Database | PostgreSQL |
| ORM | SQLAlchemy |
| Database migrations | Alembic |
| PostgreSQL driver | Psycopg 3 |
| Python environment | uv |
| Testing | Pytest, HTTPX |
| Frontend | React 19, TypeScript |
| Frontend build tool | Vite |
| Routing | React Router |
| HTTP client | Axios |
| Charts | Recharts |
| Icons | Lucide React |
| Frontend linting | Oxlint |
| Version control | Git |

---

## Dataset

The project uses the **Credit Card Fraud Detection dataset** from Kaggle, commonly associated with the European cardholder transaction dataset published by `mlg-ulb`.

Original dataset:

- Total transactions: 284,807
- Total features: 31
- Fraudulent transactions: 492
- Legitimate transactions: 284,315

The target variable is `Class`:

- `0` — Legitimate transaction
- `1` — Fraudulent transaction

The dataset is highly imbalanced, making accuracy alone an unsuitable measure of model performance.

Dataset source: [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

---

## Data Preprocessing and Feature Engineering

### Data Cleaning

The preprocessing stage removed 1,081 excess exact duplicate rows.

| Description | Transactions |
|---|---:|
| Original dataset | 284,807 |
| Removed excess duplicates | 1,081 |
| Cleaned dataset | 283,726 |
| Legitimate transactions | 283,253 |
| Fraudulent transactions | 473 |

The resulting fraud rate is approximately 0.1667%.

### Feature Engineering

The model uses 32 input features:

- `Time`
- `V1` through `V28`
- `Amount`
- `Hour`
- `LogAmount`

The target variable is `Class`.

The original PCA-transformed features `V1`–`V28` are retained. Additional time and amount transformations are used to provide further information to the models.

### Dataset Splitting

A stratified two-stage split was used with `random_state=2026`.

| Dataset | Rows | Fraud | Legitimate |
|---|---:|---:|---:|
| Training | 198,608 | 331 | 198,277 |
| Validation | 42,559 | 71 | 42,488 |
| Final Test | 42,559 | 71 | 42,488 |

The validation set was used for model selection and threshold optimization. The final test set was reserved for evaluating the selected configurations.

---

## Model Development

Eight model experiments were conducted.

| Model | Approach |
|---|---|
| Logistic Regression | Classical machine learning |
| Decision Tree | Classical machine learning |
| Random Forest | Ensemble learning |
| XGBoost | Gradient-boosted decision trees |
| ANN | PyTorch artificial neural network |
| Weighted ANN | Neural network with class weighting |
| Focal Loss ANN | Neural network using focal loss |
| Autoencoder | Neural-network-based anomaly detection |

These experiments were used to investigate different approaches to imbalanced fraud classification.

**Important:** The research pipeline evaluates eight experiments, but the current backend prediction service integrates the XGBoost model only.

### Selected XGBoost Configuration

The selected XGBoost experiment used the following configuration:

| Parameter | Value |
|---|---|
| Estimators | 500 |
| Maximum depth | 5 |
| Learning rate | 0.05 |
| Subsample | 0.8 |
| Column sample by tree | 0.8 |
| Class weighting | `scale_pos_weight = negative / positive` |
| Objective | `binary:logistic` |
| Evaluation metric | `aucpr` |
| Tree method | `hist` |
| Random state | 42 |

---

## Model Evaluation

Fraud detection requires evaluating the trade-off between precision and recall.

The project uses:

- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- Confusion matrices
- Precision-recall curves
- ROC curves
- Threshold analysis

### Validation Results

The selected XGBoost validation configuration achieved:

| Metric | Result |
|---|---:|
| Precision | 95.38% |
| Recall | 87.32% |
| F1-score | 0.9118 |
| ROC-AUC | 0.9852 |
| PR-AUC | 0.8810 |

### Final Test Results

The following results were obtained on the final test set.

| Model / Configuration | Precision | Recall | F1-score |
|---|---:|---:|---:|
| XGBoost — Default threshold 0.5 | 84.375% | 76.056% | 0.8000 |
| XGBoost — Tuned threshold | 12.266% | 83.099% | 0.2138 |
| Weighted ANN — Tuned threshold | 16.854% | 84.507% | 0.2810 |
| Focal Loss ANN — Tuned threshold | 7.702% | 87.324% | 0.1416 |

The tuned thresholds were selected using validation data and frozen before final test evaluation.

XGBoost was selected as the preferred configuration based on its precision and F1-score balance among the tested final-test configurations. This does not establish that it is universally superior to every alternative.

### Why Accuracy Is Not Enough

With a fraud rate of approximately 0.1667%, a model can achieve very high accuracy simply by predicting most transactions as legitimate.

Precision, recall, F1-score, and PR-AUC provide more useful insight into performance on the minority fraud class.

---

## Backend Documentation

The backend is a REST API developed using FastAPI.

It handles transaction validation, model inference, risk classification, database persistence, and prediction history retrieval.

### Backend Architecture

The backend follows a layered application structure:

| Layer | Responsibility |
|---|---|
| `api/routes` | HTTP endpoints and request/response schemas |
| `core` | Application settings and database connection |
| `models` | SQLAlchemy database models |
| `repositories` | Database access operations |
| `services` | Prediction and inference logic |

### Backend Directory Structure

```text
backend/
├── __init__.py
└── app/
    ├── __init__.py
    ├── main.py
    ├── api/
    │   ├── __init__.py
    │   └── routes/
    │       ├── __init__.py
    │       ├── health.py
    │       └── predictions.py
    ├── core/
    │   ├── config.py
    │   └── database.py
    ├── models/
    │   ├── __init__.py
    │   ├── prediction.py
    │   └── transaction.py
    ├── repositories/
    │   ├── __init__.py
    │   ├── prediction_repository.py
    │   └── transaction_repository.py
    └── services/
        ├── __init__.py
        └── prediction_service.py
```

### Backend Prerequisites

- Python 3.12
- PostgreSQL
- uv package manager
- Git

### Installation

Clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd 03FinancialFraudDetection
```

Install dependencies using uv:

```bash
uv sync --group dev
```

This installs the dependencies defined in `pyproject.toml` and uses `uv.lock` for reproducible dependency resolution.

Activate the environment in Git Bash:

```bash
source .venv/Scripts/activate
```

Alternatively, run Python commands through `uv run` without manually activating the environment.

### Environment Configuration

The backend reads its configuration through Pydantic Settings from a root-level `.env` file.

Create a `.env` file in the project root:

```env
DATABASE_URL=postgresql+psycopg://postgres:YOUR_PASSWORD@localhost:5432/fraudguard
```

Replace the username, password, host, and database name with your own PostgreSQL configuration.

Do not commit `.env` or expose database credentials in source control.

The backend expects `DATABASE_URL` to be configured before the database engine is initialized.

### Database Setup

Create a PostgreSQL database for the project.

For example, using PostgreSQL:

```sql
CREATE DATABASE fraudguard;
```

Configure the corresponding connection string in `.env`.

The project includes Alembic configuration and migration files. Once the database connection is configured, apply the available migrations:

```bash
uv run alembic upgrade head
```

### Running the Backend

Start the FastAPI development server from the project root:

```bash
uv run uvicorn backend.app.main:app --reload
```

The API will normally be available at:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

Alternative OpenAPI documentation:

```text
http://127.0.0.1:8000/redoc
```

---

## API Reference

The API is versioned under:

```text
/api/v1
```

### Health Check

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/v1/health/` | Check API health |

Example:

```bash
curl http://127.0.0.1:8000/api/v1/health/
```

### Single Transaction Prediction

| Method | Endpoint |
|---|---|
| POST | `/api/v1/predict/` |

The request requires:

- `Time`
- `Amount`
- `V1` through `V28`

Example request:

```json
{
  "Time": 10000,
  "Amount": 125.50,
  "V1": 0.1,
  "V2": -0.2,
  "V3": 0.3,
  "V4": -0.1,
  "V5": 0.2,
  "V6": 0.1,
  "V7": -0.3,
  "V8": 0.2,
  "V9": 0.1,
  "V10": -0.1,
  "V11": 0.2,
  "V12": -0.2,
  "V13": 0.1,
  "V14": -0.1,
  "V15": 0.2,
  "V16": 0.1,
  "V17": -0.2,
  "V18": 0.1,
  "V19": -0.1,
  "V20": 0.2,
  "V21": 0.1,
  "V22": -0.1,
  "V23": 0.2,
  "V24": 0.1,
  "V25": -0.1,
  "V26": 0.2,
  "V27": 0.1,
  "V28": -0.1
}
```

The values above are illustrative request values, not a real transaction or a validated fraud example.

Example response structure:

```json
{
  "fraud_probability": 0.025,
  "fraud_percentage": 2.5,
  "risk_level": "Low",
  "recommended_action": "..."
}
```

The recommended action is generated by the backend risk logic.

### Batch Prediction

| Method | Endpoint |
|---|---|
| POST | `/api/v1/predict/batch` |

Batch requests use the following structure:

```json
{
  "transactions": [
    {
      "Time": 10000,
      "Amount": 125.50
    }
  ]
}
```

Each transaction must contain all required fields, including `V1` through `V28`.

The API accepts between 1 and 1,000 transactions per batch.

### Prediction History

| Method | Endpoint |
|---|---|
| GET | `/api/v1/predict/history` |

Supported query parameters:

| Parameter | Description |
|---|---|
| `limit` | Number of records (default 20, maximum 100) |
| `offset` | Number of records to skip |
| `risk_level` | Filter by risk classification |
| `model_version` | Filter by model version |

Example:

```bash
curl "http://127.0.0.1:8000/api/v1/predict/history?limit=20&offset=0"
```

### Individual Prediction Record

| Method | Endpoint |
|---|---|
| GET | `/api/v1/predict/history/{prediction_id}` |

Example:

```bash
curl "http://127.0.0.1:8000/api/v1/predict/history/1"
```

The API returns a 404 response when the requested prediction record does not exist.

---

## Database

FraudGuard uses PostgreSQL to persist transaction and prediction records.

SQLAlchemy provides ORM-based database interaction, while Psycopg 3 provides the PostgreSQL driver.

The database layer includes:

- SQLAlchemy engine configuration.
- Reusable database sessions.
- ORM base class.
- Transaction and prediction models.
- Prediction and transaction repositories.
- Database migrations managed through Alembic.

Prediction history stores information including:

- Prediction identifier.
- Transaction identifier.
- Transaction time.
- Transaction amount.
- Model score.
- Risk level.
- Recommended action.
- Model version.
- Prediction timestamp.

---

## Risk Classification

The application uses the following demonstration risk bands:

| Risk Level | Model Score |
|---|---|
| Low | Below 0.10 |
| Medium | 0.10 to below 0.30 |
| High | 0.30 to below 0.70 |
| Critical | 0.70 and above |

These thresholds are application-level demonstration rules, not a validated banking risk policy.

---

## Frontend Documentation

The frontend is a React 19 application built with TypeScript and Vite.

### Frontend Features

- Overview dashboard.
- Live fraud prediction.
- Transaction history.
- Model research visualizations.
- About project page.

### Installation

Navigate to the frontend directory:

```bash
cd frontend
```

Install dependencies:

```bash
npm ci
```

Create a local environment file:

```bash
cp .env.example .env
```

Configure the backend API URL:

```env
VITE_API_BASE_URL=http://127.0.0.1:8000/api/v1
```

Start the development server:

```bash
npm run dev
```

Open:

```text
http://localhost:5173
```

### Frontend Scripts

| Command | Description |
|---|---|
| `npm run dev` | Start development server |
| `npm run build` | TypeScript checks and production build |
| `npm run lint` | Run Oxlint |
| `npm run preview` | Preview production build |

The production build is generated in `frontend/dist/`.

For more frontend-specific information, see [`frontend/README.md`](frontend/README.md).

---

## Project Structure

```text
03FinancialFraudDetection/
│
├── backend/
│   └── app/
│       ├── api/
│       │   └── routes/
│       ├── core/
│       ├── models/
│       ├── repositories/
│       └── services/
│
├── frontend/
│   ├── public/
│   │   └── research/
│   └── src/
│       ├── components/
│       ├── pages/
│       └── services/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── migrations/
├── notebooks/
├── outputs/
│   ├── charts/
│   ├── models/
│   └── reports/
│
├── tests/
├── alembic.ini
├── main.py
├── pyproject.toml
├── uv.lock
└── README.md
```

Some directories contain locally generated files or artifacts that are intentionally excluded from Git.

---

## Testing and Code Quality

The project includes tests for:

- API behavior.
- Feature processing.
- Model inference.
- Repository operations.
- Risk engine.
- Data splitting.

Run the test suite:

```bash
uv run pytest
```

Run Ruff checks:

```bash
uv run ruff check .
```

For the frontend:

```bash
cd frontend
npm run build
npm run lint
```

---

## Limitations and Responsible Use

FraudGuard is an academic and research demonstration, not a production banking fraud detection platform.

Important limitations:

1. **Class imbalance:** Fraudulent transactions form a very small portion of the dataset.
2. **Model calibration:** Model scores should not automatically be interpreted as calibrated real-world fraud probabilities.
3. **PCA features:** `V1`–`V28` are transformed features. Arbitrary or zero-filled values do not represent realistic transaction inputs.
4. **Research versus deployment:** Eight model experiments were conducted, but the current API inference integration serves XGBoost (`xgboost-v1`).
5. **Risk thresholds:** Risk bands are demonstration rules and have not been validated as financial institution policies.
6. **Dataset limitations:** Historical dataset performance does not guarantee performance on new or real-time transaction distributions.

The system should not be used to make real financial, credit, or fraud-investigation decisions without extensive additional validation, calibration, security review, monitoring, and regulatory assessment.

---

## Future Improvements

Potential areas for further development include:

- Model monitoring and performance drift detection.
- Probability calibration.
- Explainable AI using SHAP.
- Advanced threshold selection based on business costs.
- Automated model retraining.
- Authentication and role-based access control.
- Production deployment using Docker.
- CI/CD automation.
- More robust real-time inference and monitoring.
- Additional model integrations through a model registry.

---

## Author and Project

**FraudGuard — Machine Learning Based Credit Card Fraud Detection**

Developed as a data science and AI project exploring imbalanced classification, machine learning, deep learning, backend engineering, and interactive model deployment.