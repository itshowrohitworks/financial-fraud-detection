
import { useState, type FormEvent } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  LoaderCircle,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  Zap,
} from "lucide-react";

import {
  predictTransaction,
  type PredictionResponse,
  type TransactionInput,
} from "../services/predictionService";

const createInitialTransaction = (): TransactionInput => {
  const transaction = {
    Time: 0,
    Amount: 0,
  } as TransactionInput;

  for (let i = 1; i <= 28; i++) {
    transaction[`V${i}`] = 0;
  }

  return transaction;
};

function LivePrediction() {
  const [transaction, setTransaction] = useState<TransactionInput>(
    createInitialTransaction
  );

  const [result, setResult] = useState<PredictionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const updateField = (field: string, value: string) => {
    const numericValue = value === "" ? 0 : Number(value);

    setTransaction((previous) => ({
      ...previous,
      [field]: numericValue,
    }));

    setResult(null);
    setError("");
  };

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();

    if (
      !Number.isFinite(transaction.Time) ||
      !Number.isFinite(transaction.Amount) ||
      transaction.Time < 0 ||
      transaction.Amount < 0
    ) {
      setError("Please enter valid, non-negative Time and Amount values.");
      return;
    }

    for (let i = 1; i <= 28; i++) {
      const value = transaction[`V${i}`];

      if (typeof value !== "number" || !Number.isFinite(value)) {
        setError(`Please enter a valid numeric value for V${i}.`);
        return;
      }
    }

    try {
      setLoading(true);
      setError("");
      setResult(null);

      const prediction = await predictTransaction(transaction);
      setResult(prediction);
    } catch (err: unknown) {
      console.error("Prediction request failed:", err);

      setError(
        "Unable to generate prediction. Check that the FastAPI backend is running and try again."
      );
    } finally {
      setLoading(false);
    }
  };

  const resetForm = () => {
    setTransaction(createInitialTransaction());
    setResult(null);
    setError("");
  };

  const isHighRisk =
    result?.risk_level.toLowerCase() === "high" ||
    result?.risk_level.toLowerCase() === "critical";

  return (
    <div className="prediction-page">
      <div className="page-heading">
        <div>
          <span className="eyebrow">FRAUD DETECTION / INFERENCE ENGINE</span>
          <h1>Live Transaction Prediction</h1>
          <p>
            Submit transaction features to evaluate potential fraudulent
            activity using the selected machine learning model.
          </p>
        </div>

        <div className="date-display">
          <span className="status-dot" />
          Prediction API
        </div>
      </div>

      <div className="prediction-layout">
        <section className="panel prediction-form-panel">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">TRANSACTION INPUT</span>
              <h2>Transaction Details</h2>
            </div>
            <Zap size={21} />
          </div>

          <form onSubmit={handleSubmit}>
            <div className="prediction-basic-grid">
              <label className="prediction-field">
                <span>Transaction Time (seconds)</span>
                <input
                  type="number"
                  min="0"
                  step="any"
                  value={transaction.Time}
                  onChange={(event) =>
                    updateField("Time", event.target.value)
                  }
                  required
                />
                <small>Elapsed time from the dataset reference point.</small>
              </label>

              <label className="prediction-field">
                <span>Transaction Amount</span>
                <input
                  type="number"
                  min="0"
                  step="any"
                  value={transaction.Amount}
                  onChange={(event) =>
                    updateField("Amount", event.target.value)
                  }
                  required
                />
                <small>Amount in the dataset's original currency units.</small>
              </label>
            </div>

            <div className="feature-section-heading">
              <div>
                <h3>Anonymized Features</h3>
                <p>Enter the 28 transformed transaction features.</p>
              </div>
              <span>28 FEATURES</span>
            </div>

            <div className="feature-input-grid">
              {Array.from({ length: 28 }, (_, index) => {
                const field = `V${index + 1}`;

                return (
                  <label className="prediction-field" key={field}>
                    <span>{field}</span>
                    <input
                      type="number"
                      step="any"
                      value={transaction[field] ?? 0}
                      onChange={(event) =>
                        updateField(field, event.target.value)
                      }
                      required
                    />
                  </label>
                );
              })}
            </div>

            <div className="prediction-warning">
              <AlertTriangle size={17} />
              <p>
                V1–V28 are anonymized PCA-transformed features, not ordinary
                business fields. Zero values are placeholders for this form.
                For meaningful predictions, use actual feature values
                transformed with the same preprocessing pipeline as the
                training data.
              </p>
            </div>

            {error && (
              <div className="prediction-error" role="alert">
                <AlertTriangle size={17} />
                <span>{error}</span>
              </div>
            )}

            <div className="prediction-form-actions">
              <button
                type="button"
                className="prediction-reset-button"
                onClick={resetForm}
                disabled={loading}
              >
                <RotateCcw size={16} />
                Reset
              </button>

              <button
                type="submit"
                className="prediction-submit-button"
                disabled={loading}
              >
                {loading ? (
                  <>
                    <LoaderCircle className="spin-icon" size={17} />
                    Analyzing...
                  </>
                ) : (
                  <>
                    <ShieldCheck size={17} />
                    Analyze Transaction
                  </>
                )}
              </button>
            </div>
          </form>
        </section>

        <section className="prediction-result-column">
          <div className="panel prediction-result-panel">
            <div className="panel-heading">
              <div>
                <span className="eyebrow">MODEL OUTPUT</span>
                <h2>Prediction Result</h2>
              </div>
              <ShieldAlert size={21} />
            </div>

            {!result && !loading && (
              <div className="prediction-empty">
                <div className="prediction-empty-icon">
                  <ShieldCheck size={32} />
                </div>
                <h3>Awaiting Transaction</h3>
                <p>
                  Submit transaction details to see the model's fraud
                  assessment and recommended action.
                </p>
              </div>
            )}

            {loading && (
              <div className="prediction-empty">
                <LoaderCircle className="spin-icon" size={34} />
                <h3>Analyzing Transaction</h3>
                <p>The model is processing the supplied features.</p>
              </div>
            )}

            {result && (
              <div className="prediction-result-content">
                <div
                  className={`prediction-risk-icon ${
                    isHighRisk ? "risk-high" : "risk-normal"
                  }`}
                >
                  {isHighRisk ? (
                    <ShieldAlert size={30} />
                  ) : (
                    <CheckCircle2 size={30} />
                  )}
                </div>

                <span className="result-label">ASSESSED RISK LEVEL</span>

                <h3
                  className={`risk-level-text ${
                    isHighRisk ? "risk-text-high" : "risk-text-normal"
                  }`}
                >
                  {result.risk_level}
                </h3>

                <div className="prediction-score">
                  <span>Model fraud score</span>
                  <strong>
                    {Number(result.fraud_percentage).toFixed(2)}%
                  </strong>
                </div>

                <div className="prediction-score-track">
                  <div
                    className={`prediction-score-fill ${
                      isHighRisk ? "risk-fill-high" : "risk-fill-normal"
                    }`}
                    style={{
                      width: `${Math.min(
                        100,
                        Math.max(0, result.fraud_percentage)
                      )}%`,
                    }}
                  />
                </div>

                <div className="recommended-action">
                  <span>RECOMMENDED ACTION</span>
                  <p>{result.recommended_action}</p>
                </div>

                <p className="prediction-disclaimer">
                  This is a machine learning model score from a research
                  demonstration, not a calibrated banking probability or
                  an automatic transaction decision.
                </p>
              </div>
            )}
          </div>

          <div className="panel prediction-model-info">
            <span className="eyebrow">MODEL INFORMATION</span>
            <h3>XGBoost Classifier</h3>

            <div className="model-info-row">
              <span>Model type</span>
              <strong>Gradient Boosting</strong>
            </div>

            <div className="model-info-row">
              <span>Input features</span>
              <strong>30 raw inputs</strong>
            </div>

            <div className="model-info-row">
              <span>Inference mode</span>
              <strong>REST API</strong>
            </div>

            <div className="model-info-row">
              <span>Storage</span>
              <strong>PostgreSQL</strong>
            </div>
          </div>
        </section>
      </div>

      <footer className="dashboard-footer">
        <span>FraudGuard · Live Prediction</span>
        <span>Research & Demonstration Project</span>
      </footer>
    </div>
  );
}

export default LivePrediction;