
import {
  Activity,
  BrainCircuit,
  ChartNoAxesCombined,
  CheckCircle2,
  Database,
  FlaskConical,
  Gauge,
  GitCompareArrows,
  ShieldAlert,
  Target,
  TrendingUp,
} from "lucide-react";

const modelResults = [
  {
    name: "XGBoost - Default",
    threshold: "0.500000",
    precision: 84.38,
    recall: 76.06,
    f1: 0.8,
    rocAuc: 96.30,
    prAuc: 78.95,
    tn: 42478,
    fp: 10,
    fn: 17,
    tp: 54,
    selected: true,
  },
  {
    name: "XGBoost - 90% Recall Target",
    threshold: "0.00183093",
    precision: 12.27,
    recall: 83.10,
    f1: 0.2138,
    rocAuc: 96.30,
    prAuc: 78.95,
    tn: 42066,
    fp: 422,
    fn: 12,
    tp: 59,
    selected: false,
  },
  {
    name: "Weighted ANN - 90% Recall Target",
    threshold: "0.73614573",
    precision: 16.85,
    recall: 84.51,
    f1: 0.281,
    rocAuc: 95.58,
    prAuc: 65.95,
    tn: 42192,
    fp: 296,
    fn: 11,
    tp: 60,
    selected: false,
  },
  {
    name: "Focal Loss ANN - 90% Recall Target",
    threshold: "0.11855503",
    precision: 7.70,
    recall: 87.32,
    f1: 0.1416,
    rocAuc: 95.24,
    prAuc: 70.79,
    tn: 41745,
    fp: 743,
    fn: 9,
    tp: 62,
    selected: false,
  },
];

const researchTracks = [
  {
    name: "Logistic Regression",
    type: "Classical ML",
    description:
      "Linear classification baseline with class balancing.",
  },
  {
    name: "Decision Tree",
    type: "Tree-based ML",
    description:
      "Interpretable rule-based classification model.",
  },
  {
    name: "Random Forest",
    type: "Ensemble Learning",
    description:
      "Ensemble of decision trees to capture nonlinear patterns.",
  },
  {
    name: "XGBoost",
    type: "Gradient Boosting",
    description:
      "Boosted decision trees with imbalance-aware training.",
  },
  {
    name: "ANN",
    type: "Deep Learning",
    description:
      "Feed-forward neural network trained using standard binary classification loss.",
  },
  {
    name: "Weighted ANN",
    type: "Deep Learning",
    description:
      "Neural network using weighted loss to address class imbalance.",
  },
  {
    name: "Focal Loss ANN",
    type: "Deep Learning",
    description:
      "Focal loss emphasizes difficult-to-classify examples.",
  },
  {
    name: "Autoencoder",
    type: "Unsupervised Learning",
    description:
      "Reconstruction-based anomaly detection approach.",
  },
];

function MetricBar({
  label,
  value,
}: {
  label: string;
  value: number;
}) {
  return (
    <div className="research-metric-bar">
      <div>
        <span>{label}</span>
        <strong>{value.toFixed(2)}%</strong>
      </div>
      <div className="research-progress-track">
        <div
          className="research-progress-fill"
          style={{ width: `${Math.min(value, 100)}%` }}
        />
      </div>
    </div>
  );
}

export default function ModelResearch() {
  return (
    <div className="page-content research-page">
      <div className="page-heading">
        <div>
          <div className="eyebrow">
            FRAUD DETECTION / EXPERIMENTAL ANALYSIS
          </div>
          <h1>Model Research & Evaluation</h1>
          <p>
            An experimental comparison of classical machine learning,
            ensemble methods and neural networks for imbalanced
            credit card fraud detection.
          </p>
        </div>
      </div>

      <section className="research-hero panel">
        <div className="research-hero-content">
          <span className="research-section-label">
            <FlaskConical size={15} />
            RESEARCH OVERVIEW
          </span>
          <h2>Finding the right balance between fraud detection and false alarms</h2>
          <p>
            Fraud detection is an imbalanced classification problem.
            A useful model must identify fraudulent transactions
            while avoiding excessive false positives. This research
            compares multiple learning approaches and evaluates
            threshold selection using held-out test data.
          </p>
        </div>

        <div className="research-hero-icon">
          <BrainCircuit size={54} />
        </div>
      </section>

      <div className="research-section-heading">
        <div>
          <span className="research-section-label">
            <Database size={15} />
            DATASET PROFILE
          </span>
          <h2>Understanding the data</h2>
        </div>
      </div>

      <div className="research-stat-grid">
        <div className="research-stat-card">
          <span>Total cleaned transactions</span>
          <strong>283,726</strong>
          <small>After duplicate removal</small>
        </div>

        <div className="research-stat-card">
          <span>Legitimate transactions</span>
          <strong>283,253</strong>
          <small>Majority class</small>
        </div>

        <div className="research-stat-card">
          <span>Fraudulent transactions</span>
          <strong>473</strong>
          <small>Minority class</small>
        </div>

        <div className="research-stat-card">
          <span>Fraud rate</span>
          <strong>0.1667%</strong>
          <small>Severe class imbalance</small>
        </div>
      </div>

      <section className="panel research-panel">
        <div className="panel-heading">
          <div>
            <h2>Feature Engineering & Evaluation Setup</h2>
            <p>Data preparation and experimental methodology.</p>
          </div>
          <Activity size={20} />
        </div>

        <div className="research-method-grid">
          <div>
            <span className="research-method-label">Input features</span>
            <strong>32 features</strong>
            <p>
              Time, Amount, V1–V28, engineered Hour and LogAmount.
            </p>
          </div>

          <div>
            <span className="research-method-label">Target variable</span>
            <strong>Class</strong>
            <p>Binary classification: legitimate or fraudulent.</p>
          </div>

          <div>
            <span className="research-method-label">Data split</span>
            <strong>70 / 15 / 15</strong>
            <p>Training, validation and test with stratification.</p>
          </div>

          <div>
            <span className="research-method-label">Random state</span>
            <strong>2026</strong>
            <p>Fixed split configuration for reproducibility.</p>
          </div>
        </div>
      </section>

      <div className="research-section-heading">
        <div>
          <span className="research-section-label">
            <GitCompareArrows size={15} />
            MODEL EXPERIMENTS
          </span>
          <h2>Models investigated</h2>
          <p>
            Eight approaches were explored across classical ML,
            ensemble learning, deep learning and anomaly detection.
          </p>
        </div>
      </div>

      <div className="research-model-grid">
        {researchTracks.map((model, index) => (
          <div className="research-model-card" key={model.name}>
            <div className="research-model-number">
              {String(index + 1).padStart(2, "0")}
            </div>
            <span>{model.type}</span>
            <h3>{model.name}</h3>
            <p>{model.description}</p>
          </div>
        ))}
      </div>

      <div className="research-section-heading">
        <div>
          <span className="research-section-label">
            <ChartNoAxesCombined size={15} />
            FINAL TEST RESULTS
          </span>
          <h2>Configuration comparison</h2>
          <p>
            Metrics below are from the supplied final test comparison
            CSV. Thresholds were selected during validation and then
            evaluated on the held-out test set.
          </p>
        </div>
      </div>

      <section className="panel research-panel">
        <div className="research-table-wrapper">
          <table className="research-table">
            <thead>
              <tr>
                <th>Configuration</th>
                <th>Threshold</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1</th>
                <th>ROC-AUC</th>
                <th>PR-AUC</th>
              </tr>
            </thead>

            <tbody>
              {modelResults.map((result) => (
                <tr key={result.name}>
                  <td>
                    <div className="research-config-name">
                      {result.name}
                      {result.selected && (
                        <span className="research-selected-tag">
                          Selected
                        </span>
                      )}
                    </div>
                  </td>
                  <td>{result.threshold}</td>
                  <td>{result.precision.toFixed(2)}%</td>
                  <td>{result.recall.toFixed(2)}%</td>
                  <td>{result.f1.toFixed(4)}</td>
                  <td>{result.rocAuc.toFixed(2)}%</td>
                  <td>{result.prAuc.toFixed(2)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <div className="research-section-heading">
        <div>
          <span className="research-section-label">
            <Target size={15} />
            CONFUSION MATRIX ANALYSIS
          </span>
          <h2>Understanding classification errors</h2>
          <p>
            False positives and false negatives reveal the practical
            trade-offs between model configurations.
          </p>
        </div>
      </div>

      <section className="panel research-panel">
        <div className="research-table-wrapper">
          <table className="research-table">
            <thead>
              <tr>
                <th>Configuration</th>
                <th>True Negatives</th>
                <th>False Positives</th>
                <th>False Negatives</th>
                <th>True Positives</th>
              </tr>
            </thead>
            <tbody>
              {modelResults.map((result) => (
                <tr key={result.name}>
                  <td>{result.name}</td>
                  <td>{result.tn.toLocaleString("en-IN")}</td>
                  <td className="research-fp">
                    {result.fp.toLocaleString("en-IN")}
                  </td>
                  <td className="research-fn">
                    {result.fn.toLocaleString("en-IN")}
                  </td>
                  <td className="research-tp">
                    {result.tp.toLocaleString("en-IN")}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="research-explanation-grid">
          <div>
            <strong>False Positive (FP)</strong>
            <p>
              A legitimate transaction incorrectly flagged as
              fraudulent. High false positives can create unnecessary
              reviews and customer friction.
            </p>
          </div>

          <div>
            <strong>False Negative (FN)</strong>
            <p>
              A fraudulent transaction incorrectly classified as
              legitimate. These missed cases represent potential
              fraud exposure.
            </p>
          </div>
        </div>
      </section>

      <div className="research-section-heading">
        <div>
          <span className="research-section-label">
            <TrendingUp size={15} />
            EXPERIMENTAL VISUALIZATIONS
          </span>
          <h2>Model evaluation charts</h2>
          <p>
            Visual evidence from the model training and evaluation
            pipeline.
          </p>
        </div>
      </div>

      
<div className="research-chart-grid">
  <div className="panel research-chart-card">
    <h3>Final Test Confusion Matrices</h3>
    <p>Classification outcomes across tested configurations.</p>
    <div className="research-chart-viewport">
      <img
        src="/research/final_test_confusion_matrices.png"
        alt="Final test confusion matrices"
      />
    </div>
  </div>

  <div className="panel research-chart-card">
    <h3>Model Comparison</h3>
    <p>Comparison of model evaluation metrics.</p>
    <div className="research-chart-viewport">
      <img src="/research/model_comparison.png" alt="Model comparison chart" />
    </div>
  </div>

  <div className="panel research-chart-card">
    <h3>ROC Curves</h3>
    <p>True positive rate against false positive rate.</p>
    <div className="research-chart-viewport">
      <img src="/research/roc_curves.png" alt="ROC curves" />
    </div>
  </div>

  <div className="panel research-chart-card">
    <h3>Precision-Recall Curves</h3>
    <p>Precision and recall behavior across thresholds.</p>
    <div className="research-chart-viewport">
      <img
        src="/research/precision_recall_curves.png"
        alt="Precision recall curves"
      />
    </div>
  </div>

  <div className="panel research-chart-card">
    <h3>Threshold Analysis</h3>
    <p>Effect of classification threshold selection.</p>
    <div className="research-chart-viewport">
      <img
        src="/research/threshold_analysis.png"
        alt="Threshold analysis"
      />
    </div>
  </div>

  <div className="panel research-chart-card">
    <h3>Neural Network Training</h3>
    <p>Focal loss ANN training history.</p>
    <div className="research-chart-viewport">
      <img
        src="/research/ann_focal_training_history.png"
        alt="Focal loss ANN training history"
      />
    </div>
  </div>
</div>


      <div className="research-section-heading">
        <div>
          <span className="research-section-label">
            <Gauge size={15} />
            THRESHOLD ANALYSIS
          </span>
          <h2>Why the classification threshold matters</h2>
        </div>
      </div>

      <section className="panel research-panel">
        <p className="research-body-copy">
          A classification model produces a score. The decision
          threshold determines when that score is treated as a
          positive fraud prediction. Lowering the threshold can
          identify more fraud cases, but it can also increase false
          alarms.
        </p>

        <div className="research-threshold-grid">
          <div>
            <span>Default XGBoost threshold</span>
            <strong>0.50</strong>
            <MetricBar label="Recall" value={76.06} />
            <MetricBar label="Precision" value={84.38} />
            <small>10 false positives · 17 false negatives</small>
          </div>

          <div>
            <span>Recall-target XGBoost threshold</span>
            <strong>0.00183093</strong>
            <MetricBar label="Recall" value={83.10} />
            <MetricBar label="Precision" value={12.27} />
            <small>422 false positives · 12 false negatives</small>
          </div>
        </div>
      </section>

      <div className="research-section-heading">
        <div>
          <span className="research-section-label">
            <CheckCircle2 size={15} />
            FINAL MODEL SELECTION
          </span>
          <h2>Why XGBoost was selected</h2>
        </div>
      </div>

      <section className="panel research-selection-panel">
        <div className="research-selection-header">
          <div className="research-selection-icon">
            <CheckCircle2 size={26} />
          </div>
          <div>
            <span>PRIMARY DEMONSTRATION MODEL</span>
            <h2>XGBoost Classifier</h2>
          </div>
        </div>

        <p>
          Among the four configurations in the supplied final-test
          comparison, XGBoost at the default 0.5 threshold achieved
          the strongest precision and F1-score balance. It recorded
          84.38% precision, 76.06% recall and an F1-score of 0.8000,
          with only 10 false positives on the test set.
        </p>

        <div className="research-selection-metrics">
          <div>
            <strong>84.38%</strong>
            <span>Precision</span>
          </div>
          <div>
            <strong>76.06%</strong>
            <span>Recall</span>
          </div>
          <div>
            <strong>0.8000</strong>
            <span>F1-score</span>
          </div>
          <div>
            <strong>10</strong>
            <span>False positives</span>
          </div>
        </div>

        
      </section>
    </div>
  );
}
