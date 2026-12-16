import "./App.css";
import LivePrediction from "./pages/LivePrediction";
import TransactionHistory from "./pages/TransactionHistory";
import ModelResearch from "./pages/ModelResearch";
import AboutProject from "./pages/AboutProject";
import { useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  BrainCircuit,
  ChevronDown,
  CreditCard,
  Database,
  LayoutDashboard,
  Menu,
  Search,
  ShieldCheck,
  ShieldAlert,
  Clock3,
  Settings,
  Bell,
} from "lucide-react";

type Page =
  | "Overview"
  | "Live Prediction"
  | "Transaction History"
  | "Model Research"
  | "About Project";

const navigation = [
  { name: "Overview" as Page, icon: LayoutDashboard },
  { name: "Live Prediction" as Page, icon: ShieldCheck },
  { name: "Transaction History" as Page, icon: CreditCard },
  { name: "Model Research" as Page, icon: BrainCircuit },
  { name: "About Project" as Page, icon: Database },
];

function App() {
  const [activePage, setActivePage] = useState<Page>("Overview");
  const [sidebarOpen, setSidebarOpen] = useState(true);

  return (
    <div className="app-shell">
      <aside className={`sidebar ${sidebarOpen ? "" : "sidebar-closed"}`}>
        <div className="brand">
          <div className="brand-icon">
            <ShieldCheck size={25} />
          </div>
          {sidebarOpen && (
            <div className="brand-text">
              <h2>FraudGuard</h2>
              <span>INTELLIGENCE PLATFORM</span>
            </div>
          )}
        </div>

        <div className="workspace-label">
          {sidebarOpen && "WORKSPACE"}
        </div>

        <nav className="navigation">
          {navigation.map((item) => {
            const Icon = item.icon;

            return (
              <button
                key={item.name}
                className={`nav-item ${
                  activePage === item.name ? "active" : ""
                }`}
                onClick={() => setActivePage(item.name)}
                title={item.name}
              >
                <Icon size={19} />
                {sidebarOpen && <span>{item.name}</span>}
              </button>
            );
          })}
        </nav>

        <div className="sidebar-bottom">
          <div className="system-status">
            <span className="status-dot" />
            {sidebarOpen && (
              <div>
                <strong>System operational</strong>
                <span>API connection active</span>
              </div>
            )}
          </div>

          <button className="nav-item">
            <Settings size={19} />
            {sidebarOpen && <span>Settings</span>}
          </button>

          <div className="profile">
            <div className="profile-avatar">FD</div>
            {sidebarOpen && (
              <div className="profile-details">
                <strong>Fraud Detection</strong>
                <span>ML Analytics</span>
              </div>
            )}
            {sidebarOpen && <ChevronDown size={16} />}
          </div>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="topbar-left">
            <button
              className="icon-button"
              onClick={() => setSidebarOpen(!sidebarOpen)}
              aria-label="Toggle sidebar"
            >
              <Menu size={21} />
            </button>

            <div className="breadcrumb">
              <span>Workspace</span>
              <span>/</span>
              <strong>{activePage}</strong>
            </div>
          </div>

          <div className="topbar-right">
            <div className="search-box">
              <Search size={17} />
              <input placeholder="Search..." />
              <kbd>⌘ K</kbd>
            </div>

            <button className="icon-button" aria-label="Notifications">
              <Bell size={19} />
            </button>

            <div className="topbar-avatar">FD</div>
          </div>
        </header>

        <div className="page-container">
          {activePage === "Overview" ? (
  <OverviewPage />
) : activePage === "Live Prediction" ? (
  <LivePrediction />
) : activePage === "Transaction History" ? (
  <TransactionHistory />
) : activePage === "Model Research" ? (
  <ModelResearch />
) : activePage === "About Project" ? (
  <AboutProject />
) : (
  <div className="page-placeholder">
    <h2>{activePage}</h2>
    <p>This section is under development.</p>
  </div>
)}
        </div>
      </main>
    </div>
  );
}

function OverviewPage() {
  return (
    <>
      <div className="page-heading">
        <div>
          <span className="eyebrow">FINANCIAL SECURITY / OVERVIEW</span>
          <h1>Fraud Analytics Dashboard</h1>
          <p>
            Monitor transaction risk, evaluate machine learning performance,
            and explore fraud detection insights.
          </p>
        </div>

        <div className="date-display">
          <Activity size={16} />
          ML Monitoring
          <span className="status-dot" />
        </div>
      </div>

      <section className="metric-grid">
        <MetricCard
          title="Dataset Transactions"
          value="283,726"
          description="Cleaned transaction records"
          icon={<Database size={21} />}
          color="blue"
        />

        <MetricCard
          title="Fraudulent Transactions"
          value="473"
          description="Confirmed fraud records"
          icon={<ShieldAlert size={21} />}
          color="red"
        />

        <MetricCard
          title="Fraud Rate"
          value="0.1667%"
          description="Dataset class distribution"
          icon={<AlertTriangle size={21} />}
          color="orange"
        />

        <MetricCard
          title="Selected Model"
          value="XGBoost"
          description="Primary demonstration model"
          icon={<BrainCircuit size={21} />}
          color="purple"
        />
      </section>

      <section className="content-grid">
        <div className="panel performance-panel">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">MODEL EVALUATION</span>
              <h2>Final Test Performance</h2>
            </div>
            <span className="panel-tag">XGBoost · Threshold 0.5</span>
          </div>

          <div className="performance-grid">
            <PerformanceMetric label="Precision" value="84.38%" />
            <PerformanceMetric label="Recall" value="76.06%" />
            <PerformanceMetric label="F1 Score" value="0.800" />
            <PerformanceMetric label="ROC-AUC" value="0.963" />
            <PerformanceMetric label="PR-AUC" value="0.7895" />
          </div>

          <div className="performance-note">
            <ShieldCheck size={18} />
            <p>
              XGBoost selected for its precision and F1 balance among the
              evaluated final-test configurations.
            </p>
          </div>
        </div>

        <div className="panel system-panel">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">APPLICATION STATUS</span>
              <h2>System Health</h2>
            </div>
            <Activity size={20} />
          </div>

          <div className="health-row">
            <div className="health-icon">
              <ShieldCheck size={20} />
            </div>
            <div>
              <strong>FastAPI Backend</strong>
              <span>REST API service</span>
            </div>
            <span className="health-badge">Operational</span>
          </div>

          <div className="health-row">
            <div className="health-icon">
              <Database size={20} />
            </div>
            <div>
              <strong>PostgreSQL</strong>
              <span>Prediction storage</span>
            </div>
            <span className="health-badge">Operational</span>
          </div>

          <div className="health-row">
            <div className="health-icon">
              <BrainCircuit size={20} />
            </div>
            <div>
              <strong>XGBoost Model</strong>
              <span>Inference engine</span>
            </div>
            <span className="health-badge">Loaded</span>
          </div>
        </div>
      </section>

      <section className="content-grid lower-grid">
        <div className="panel research-panel">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">RESEARCH OVERVIEW</span>
              <h2>Machine Learning Experiments</h2>
            </div>
            <BrainCircuit size={21} />
          </div>

          <div className="experiment-list">
            {[
              ["Logistic Regression", "Baseline"],
              ["Decision Tree", "Tree-based"],
              ["Random Forest", "Ensemble"],
              ["XGBoost", "Selected"],
              ["Artificial Neural Network", "Deep Learning"],
              ["Weighted & Focal ANN", "Imbalance Learning"],
              ["Autoencoder", "Anomaly Detection"],
            ].map(([name, category]) => (
              <div className="experiment-row" key={name}>
                <span>{name}</span>
                <span className="experiment-category">{category}</span>
              </div>
            ))}
          </div>
        </div>

        <div className="panel quick-actions">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">QUICK ACCESS</span>
              <h2>Explore Platform</h2>
            </div>
            <Activity size={20} />
          </div>

          <QuickAction
            icon={<ShieldCheck size={19} />}
            title="Run a prediction"
            description="Evaluate a transaction for potential fraud"
          />

          <QuickAction
            icon={<Clock3 size={19} />}
            title="Prediction history"
            description="Review previously evaluated transactions"
          />

          <QuickAction
            icon={<BarChart3 size={19} />}
            title="Model comparison"
            description="Explore experimental model performance"
          />
        </div>
      </section>

      <footer className="dashboard-footer">
        <span>FraudGuard · Financial Fraud Detection System</span>
        <span>Research & Demonstration Project</span>
      </footer>
    </>
  );
}

function MetricCard({
  title,
  value,
  description,
  icon,
  color,
}: {
  title: string;
  value: string;
  description: string;
  icon: React.ReactNode;
  color: string;
}) {
  return (
    <div className="metric-card">
      <div className={`metric-icon ${color}`}>{icon}</div>
      <span className="metric-title">{title}</span>
      <strong className="metric-value">{value}</strong>
      <span className="metric-description">{description}</span>
    </div>
  );
}

function PerformanceMetric({
  label,
  value,
}: {
  label: string;
  value: string;
}) {
  return (
    <div className="performance-metric">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function QuickAction({
  icon,
  title,
  description,
}: {
  icon: React.ReactNode;
  title: string;
  description: string;
}) {
  return (
    <div className="quick-action">
      <div className="quick-action-icon">{icon}</div>
      <div>
        <strong>{title}</strong>
        <span>{description}</span>
      </div>
    </div>
  );
}

export default App;