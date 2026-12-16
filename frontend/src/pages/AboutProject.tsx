
import {
  Activity,
  AlertTriangle,
  BarChart3,
  BrainCircuit,
  CheckCircle2,
  Code2,
  Database,
  GitBranch,
  Layers3,
  LockKeyhole,
  Server,
  ShieldCheck,
  Target,
  Workflow,
} from "lucide-react";

const technologies = [
  { name: "Python", role: "Core programming language" },
  { name: "Scikit-learn", role: "Classical machine learning" },
  { name: "XGBoost", role: "Gradient boosting classifier" },
  { name: "PyTorch", role: "Neural network experiments" },
  { name: "FastAPI", role: "Prediction REST API" },
  { name: "React + TypeScript", role: "Frontend application" },
  { name: "PostgreSQL", role: "Prediction history storage" },
];

const models = [
  "Logistic Regression",
  "Decision Tree",
  "Random Forest",
  "XGBoost",
  "Standard ANN",
  "Weighted ANN",
  "Focal Loss ANN",
  "Autoencoder",
];

function SectionHeading({
  icon: Icon,
  eyebrow,
  title,
  description,
}: {
  icon: typeof Target;
  eyebrow: string;
  title: string;
  description?: string;
}) {
  return (
    <div className="about-section-heading">
      <div className="about-section-icon">
        <Icon size={19} />
      </div>
      <div>
        <span className="about-eyebrow">{eyebrow}</span>
        <h2>{title}</h2>
        {description && <p>{description}</p>}
      </div>
    </div>
  );
}

function AboutProject() {
  return (
    <div className="about-page">
      <header className="about-page-header">
        <div>
          <span className="about-eyebrow">
            FRAUD DETECTION / PROJECT DOCUMENTATION
          </span>
          <h1>About FraudGuard</h1>
          <p>
            An end-to-end machine learning application for credit card
            transaction fraud detection, model evaluation and prediction
            monitoring.
          </p>
        </div>
        <div className="about-status">
          <span className="about-status-dot" />
          Research & Demonstration Project
        </div>
      </header>

      <section className="about-hero panel">
        <div className="about-hero-content">
          <span className="about-eyebrow">PROJECT OVERVIEW</span>
          <h2>Building an intelligent approach to fraud detection</h2>
          <p>
            FraudGuard explores how machine learning can distinguish
            potentially fraudulent credit card transactions from legitimate
            activity. It combines data preparation, model experimentation,
            evaluation and API-based inference in a single application.
          </p>
          <div className="about-hero-tags">
            <span>Machine Learning</span>
            <span>Deep Learning</span>
            <span>Fraud Analytics</span>
            <span>REST API</span>
          </div>
        </div>
        <div className="about-hero-visual">
          <ShieldCheck size={76} strokeWidth={1.2} />
          <span>FRAUDGUARD</span>
          <small>INTELLIGENCE PLATFORM</small>
        </div>
      </section>

      <section className="about-section">
        <SectionHeading
          icon={Target}
          eyebrow="01 / PROBLEM DEFINITION"
          title="Problem statement and objectives"
          description="Understanding the challenge this project aims to address."
        />

        <div className="about-two-column">
          <article className="panel about-content-card">
            <h3>The problem</h3>
            <p>
              Credit card fraud detection is a highly imbalanced binary
              classification problem. Fraudulent transactions represent only
              a very small proportion of all transactions, making it
              challenging for a model to identify fraud reliably.
            </p>
            <p>
              A model that predicts every transaction as legitimate could
              achieve high accuracy while failing to detect actual fraud.
              Therefore, evaluation must consider precision, recall, F1-score
              and precision-recall performance.
            </p>
          </article>

          <article className="panel about-content-card">
            <h3>Project objectives</h3>
            <ul className="about-check-list">
              <li><CheckCircle2 /> Prepare and analyze transaction data.</li>
              <li><CheckCircle2 /> Investigate classical ML and neural network models.</li>
              <li><CheckCircle2 /> Evaluate the impact of class imbalance.</li>
              <li><CheckCircle2 /> Compare classification thresholds.</li>
              <li><CheckCircle2 /> Serve predictions through a REST API.</li>
              <li><CheckCircle2 /> Store and review prediction history.</li>
            </ul>
          </article>
        </div>
      </section>

      <section className="about-section">
        <SectionHeading
          icon={Database}
          eyebrow="02 / DATASET"
          title="Understanding the data"
          description="Dataset profile after cleaning and duplicate removal."
        />

        <div className="about-stat-grid">
          <div className="panel about-stat-card">
            <Database />
            <strong>283,726</strong>
            <span>Cleaned transactions</span>
          </div>
          <div className="panel about-stat-card">
            <CheckCircle2 />
            <strong>283,253</strong>
            <span>Legitimate transactions</span>
          </div>
          <div className="panel about-stat-card">
            <AlertTriangle />
            <strong>473</strong>
            <span>Fraudulent transactions</span>
          </div>
          <div className="panel about-stat-card">
            <Activity />
            <strong>0.1667%</strong>
            <span>Fraud rate</span>
          </div>
        </div>

        <article className="panel about-content-card">
          <h3>Dataset characteristics</h3>
          <p>
            The project uses the Kaggle Credit Card Fraud Detection dataset
            (mlg-ulb). It contains anonymized European credit card transactions.
            The original dataset contained 284,807 records and 492 fraudulent
            transactions. After removing 1,081 excess exact duplicates, the
            cleaned dataset contains 283,726 records and 473 fraud cases.
          </p>
          <div className="about-note">
            <AlertTriangle size={18} />
            <p>
              The dataset is historical and anonymized. It is intended for
              research and demonstration, not as a live banking transaction
              feed.
            </p>
          </div>
        </article>
      </section>

      <section className="about-section">
        <SectionHeading
          icon={Workflow}
          eyebrow="03 / METHODOLOGY"
          title="Data preparation and feature engineering"
          description="How raw transaction records are prepared for model training and inference."
        />

        <div className="panel about-content-card">
          <div className="about-pipeline">
            <div className="about-pipeline-step">
              <span>01</span>
              <Database />
              <strong>Raw dataset</strong>
              <small>Original transaction records</small>
            </div>
            <div className="about-pipeline-arrow"><GitBranch /></div>
            <div className="about-pipeline-step">
              <span>02</span>
              <Layers3 />
              <strong>Preprocessing</strong>
              <small>Cleaning and duplicate removal</small>
            </div>
            <div className="about-pipeline-arrow"><GitBranch /></div>
            <div className="about-pipeline-step">
              <span>03</span>
              <Code2 />
              <strong>Feature engineering</strong>
              <small>32 model input features</small>
            </div>
            <div className="about-pipeline-arrow"><GitBranch /></div>
            <div className="about-pipeline-step">
              <span>04</span>
              <BrainCircuit />
              <strong>Model training</strong>
              <small>Stratified data split</small>
            </div>
          </div>

          <div className="about-feature-details">
            <div>
              <span className="about-eyebrow">INPUT FEATURES</span>
              <h3>32 features</h3>
              <p>Time, Amount, V1–V28, engineered Hour and LogAmount.</p>
            </div>
            <div>
              <span className="about-eyebrow">TARGET VARIABLE</span>
              <h3>Class</h3>
              <p>Binary target indicating legitimate or fraudulent transactions.</p>
            </div>
            <div>
              <span className="about-eyebrow">DATA SPLIT</span>
              <h3>70 / 15 / 15</h3>
              <p>Training, validation and test sets using stratified splitting.</p>
            </div>
          </div>
        </div>
      </section>

      <section className="about-section">
        <SectionHeading
          icon={BrainCircuit}
          eyebrow="04 / EXPERIMENTATION"
          title="Machine learning approaches"
          description="Eight approaches were investigated across different learning methods."
        />

        <div className="about-model-grid">
          {models.map((model, index) => (
            <div className="panel about-model-card" key={model}>
              <span className="about-model-number">
                {String(index + 1).padStart(2, "0")}
              </span>
              <BrainCircuit size={21} />
              <h3>{model}</h3>
              <span>
                {index < 2
                  ? "Classical machine learning"
                  : index < 4
                    ? "Tree-based and ensemble learning"
                    : index < 7
                      ? "Deep learning"
                      : "Anomaly detection"}
              </span>
            </div>
          ))}
        </div>
      </section>

      <section className="about-section">
        <SectionHeading
          icon={BarChart3}
          eyebrow="05 / FINAL EVALUATION"
          title="Model selection"
          description="The final demonstration model was selected by considering the precision-recall trade-off."
        />

        <div className="panel about-selection-card">
          <div className="about-selection-icon">
            <CheckCircle2 size={30} />
          </div>
          <div>
            <span className="about-eyebrow">PRIMARY DEMONSTRATION MODEL</span>
            <h3>XGBoost Classifier</h3>
            <p>
              Among the four configurations in the final-test comparison,
              XGBoost at the default 0.5 threshold provided the strongest
              precision and F1-score balance.
            </p>
          </div>
          <div className="about-selection-metrics">
            <div><strong>84.38%</strong><span>Precision</span></div>
            <div><strong>76.06%</strong><span>Recall</span></div>
            <div><strong>0.800</strong><span>F1-score</span></div>
          </div>
        </div>

        <div className="about-note">
          <AlertTriangle size={18} />
          <p>
            Lowering the classification threshold can increase fraud
            detection, but also increases false positives. Thresholds were
            selected using validation data and then evaluated on the held-out
            test set. Model scores should not be interpreted as calibrated
            banking probabilities.
          </p>
        </div>
      </section>

      <section className="about-section">
        <SectionHeading
          icon={Server}
          eyebrow="06 / SYSTEM DESIGN"
          title="Application architecture"
          description="The application connects a React frontend to a FastAPI inference service and PostgreSQL storage."
        />

        <div className="panel about-architecture">
          <div className="about-architecture-node">
            <Code2 />
            <strong>React + TypeScript</strong>
            <span>User interface</span>
          </div>
          <div className="about-architecture-connector">
            <span>HTTP / JSON</span>
            <div />
          </div>
          <div className="about-architecture-node">
            <Server />
            <strong>FastAPI</strong>
            <span>Prediction endpoints</span>
          </div>
          <div className="about-architecture-connector">
            <span>Model inference</span>
            <div />
          </div>
          <div className="about-architecture-node">
            <BrainCircuit />
            <strong>XGBoost</strong>
            <span>Fraud classification</span>
          </div>
          <div className="about-architecture-connector">
            <span>Persistence</span>
            <div />
          </div>
          <div className="about-architecture-node">
            <Database />
            <strong>PostgreSQL</strong>
            <span>Prediction history</span>
          </div>
        </div>
      </section>

      <section className="about-section">
        <SectionHeading
          icon={Code2}
          eyebrow="07 / TECHNOLOGY STACK"
          title="Tools and technologies"
          description="Technologies used to develop the research and application components."
        />

        <div className="panel about-tech-list">
          {technologies.map((technology) => (
            <div className="about-tech-row" key={technology.name}>
              <div className="about-tech-icon"><Code2 size={18} /></div>
              <strong>{technology.name}</strong>
              <span>{technology.role}</span>
            </div>
          ))}
        </div>
      </section>

      <section className="about-section">
        <SectionHeading
          icon={LockKeyhole}
          eyebrow="08 / LIMITATIONS"
          title="Limitations and future scope"
          description="Important considerations before applying this research in a production banking environment."
        />

        <div className="about-two-column">
          <article className="panel about-content-card">
            <h3>Current limitations</h3>
            <ul className="about-bullet-list">
              <li>Historical dataset rather than live transaction data.</li>
              <li>V1–V28 are anonymized PCA-transformed features.</li>
              <li>Model scores are not calibrated probabilities.</li>
              <li>Risk categories are demonstration business rules.</li>
              <li>Zero-valued input placeholders are not meaningful real transaction features.</li>
              <li>Production deployment requires security, monitoring and further validation.</li>
            </ul>
          </article>

          <article className="panel about-content-card">
            <h3>Future improvements</h3>
            <ul className="about-check-list">
              <li><CheckCircle2 /> Integrate a realistic transaction data pipeline.</li>
              <li><CheckCircle2 /> Add model explainability with SHAP.</li>
              <li><CheckCircle2 /> Introduce model drift monitoring.</li>
              <li><CheckCircle2 /> Evaluate probability calibration.</li>
              <li><CheckCircle2 /> Add authentication and role-based access.</li>
              <li><CheckCircle2 /> Build automated model retraining workflows.</li>
            </ul>
          </article>
        </div>
      </section>

      <footer className="about-footer">
        <ShieldCheck size={20} />
        <div>
          <strong>FraudGuard — Intelligence Platform</strong>
          <span>Machine Learning Research & Demonstration Project</span>
        </div>
      </footer>
    </div>
  );
}

export default AboutProject;