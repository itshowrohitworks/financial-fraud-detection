
import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertCircle,
  AlertTriangle,
  ChevronLeft,
  ChevronRight,
  Clock,
  RefreshCw,
  Search,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";

import {
  getPredictionHistory,
  type PredictionHistoryItem,
} from "../services/predictionService";

const PAGE_SIZE = 10;

function formatDate(value: string | number): string {
  const date =
    typeof value === "number"
      ? new Date(value * 1000)
      : new Date(value);

  if (Number.isNaN(date.getTime())) return "—";

  return date.toLocaleString();
}

function formatAmount(value: number): string {
  return new Intl.NumberFormat("en-IN", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  }).format(value);
}

function formatScore(value: number): string {
  const percentage = value <= 1 ? value * 100 : value;
  return `${percentage.toFixed(2)}%`;
}

function getRiskClass(riskLevel: string): string {
  switch (riskLevel.trim().toLowerCase()) {
    case "low":
      return "risk-low";
    case "medium":
      return "risk-medium";
    case "high":
      return "risk-high";
    case "critical":
      return "risk-critical";
    default:
      return "risk-unknown";
  }
}

export default function TransactionHistory() {
  const [transactions, setTransactions] = useState<
    PredictionHistoryItem[]
  >([]);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState("");

  const [search, setSearch] = useState("");
  const [riskFilter, setRiskFilter] = useState("All");
  const [modelFilter, setModelFilter] = useState("All");

  const [page, setPage] = useState(0);
  const [hasMore, setHasMore] = useState(false);
  const [selectedTransaction, setSelectedTransaction] =
    useState<PredictionHistoryItem | null>(null);

  const loadHistory = useCallback(async () => {
    setError("");

    try {
      const data = await getPredictionHistory(
        PAGE_SIZE + 1,
        page * PAGE_SIZE,
        riskFilter === "All" ? undefined : riskFilter,
        modelFilter === "All" ? undefined : modelFilter
      );

      setHasMore(data.length > PAGE_SIZE);
      setTransactions(data.slice(0, PAGE_SIZE));
    } catch {
      setError(
        "Unable to load transaction history. Check that the backend API and database are running."
      );
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }, [page, riskFilter, modelFilter]);

  useEffect(() => {
    setLoading(true);
    loadHistory();
  }, [loadHistory]);

  const handleRefresh = () => {
    setRefreshing(true);
    loadHistory();
  };

  const filteredTransactions = transactions.filter((transaction) => {
    const query = search.trim().toLowerCase();

    if (!query) return true;

    return (
      String(transaction.id).includes(query) ||
      String(transaction.transaction_id).includes(query) ||
      transaction.model_version.toLowerCase().includes(query) ||
      transaction.risk_level.toLowerCase().includes(query)
    );
  });

  const highRiskCount = transactions.filter(
    (item) => item.risk_level.toLowerCase() === "high"
  ).length;

  const mediumRiskCount = transactions.filter(
    (item) => item.risk_level.toLowerCase() === "medium"
  ).length;

  const lowRiskCount = transactions.filter(
    (item) => item.risk_level.toLowerCase() === "low"
  ).length;

  return (
    <div className="page-content">
      <div className="page-heading">
        <div>
          <div className="eyebrow">
            FRAUD DETECTION / TRANSACTION MONITORING
          </div>
          <h1>Transaction History</h1>
          <p>
            Review previously analyzed transactions, model scores,
            risk classifications and recommended actions.
          </p>
        </div>

        <button
          className="history-refresh-button"
          onClick={handleRefresh}
          disabled={refreshing || loading}
        >
          <RefreshCw
            size={16}
            className={refreshing ? "spin-icon" : ""}
          />
          Refresh
        </button>
      </div>

      <div className="history-summary-grid">
        <div className="metric-card">
          <div className="metric-icon">
            <Activity size={20} />
          </div>
          <span className="metric-label">Loaded Transactions</span>
          <strong>{transactions.length}</strong>
          <span className="metric-description">
            Current page records
          </span>
        </div>

        <div className="metric-card">
          <div className="metric-icon">
            <ShieldAlert size={20} />
          </div>
          <span className="metric-label">High Risk</span>
          <strong>{highRiskCount}</strong>
          <span className="metric-description">
            High-risk records on this page
          </span>
        </div>

        <div className="metric-card">
          <div className="metric-icon">
            <AlertTriangle size={20} />
          </div>
          <span className="metric-label">Medium Risk</span>
          <strong>{mediumRiskCount}</strong>
          <span className="metric-description">
            Medium-risk records on this page
          </span>
        </div>

        <div className="metric-card">
          <div className="metric-icon">
            <ShieldCheck size={20} />
          </div>
          <span className="metric-label">Low Risk</span>
          <strong>{lowRiskCount}</strong>
          <span className="metric-description">
            Low-risk records on this page
          </span>
        </div>
      </div>

      <section className="panel history-panel">
        <div className="panel-heading">
          <div>
            <h2>Analyzed Transactions</h2>
            <p>Records retrieved from the prediction history API.</p>
          </div>
          <span className="history-live-label">
            <span className="status-dot" />
            API Connected
          </span>
        </div>

        <div className="history-toolbar">
          <div className="history-search">
            <Search size={17} />
            <input
              type="text"
              placeholder="Search ID, risk level or model..."
              value={search}
              onChange={(event) => setSearch(event.target.value)}
            />
          </div>

          <select
            value={riskFilter}
            onChange={(event) => {
              setRiskFilter(event.target.value);
              setPage(0);
            }}
          >
            <option value="All">All Risk Levels</option>
            <option value="Low">Low Risk</option>
            <option value="Medium">Medium Risk</option>
            <option value="High">High Risk</option>
            <option value="Critical">Critical Risk</option>
          </select>

          <select
            value={modelFilter}
            onChange={(event) => {
              setModelFilter(event.target.value);
              setPage(0);
            }}
          >
            <option value="All">All Models</option>
            {[...new Set(transactions.map((item) => item.model_version))]
              .filter(Boolean)
              .map((model) => (
                <option key={model} value={model}>
                  {model}
                </option>
              ))}
          </select>
        </div>

        {error && (
          <div className="history-error">
            <AlertCircle size={18} />
            {error}
            <button onClick={handleRefresh}>Try again</button>
          </div>
        )}

        {loading ? (
          <div className="history-state">
            <RefreshCw size={24} className="spin-icon" />
            <p>Loading transaction records...</p>
          </div>
        ) : !error && filteredTransactions.length === 0 ? (
          <div className="history-state">
            <Clock size={28} />
            <h3>No transactions found</h3>
            <p>
              {transactions.length === 0
                ? "Submit a prediction from Live Prediction to create your first history record."
                : "Try changing your search or filter settings."}
            </p>
          </div>
        ) : (
          <div className="history-table-wrapper">
            <table className="history-table">
              <thead>
                <tr>
                  <th>Prediction ID</th>
                  <th>Transaction ID</th>
                  <th>Transaction Time</th>
                  <th>Amount</th>
                  <th>Fraud Score</th>
                  <th>Risk Level</th>
                  <th>Model Version</th>
                  <th>Details</th>
                </tr>
              </thead>

              <tbody>
                {filteredTransactions.map((transaction) => (
                  <tr key={transaction.id}>
                    <td>#{transaction.id}</td>
                    <td>#{transaction.transaction_id}</td>
                    <td>
                      {formatDate(transaction.predicted_at)}
                    </td>
                    <td>
                      {formatAmount(transaction.amount)}
                    </td>
                    <td>
                      {formatScore(transaction.model_score)}
                    </td>
                    <td>
                      <span
                        className={`risk-badge ${getRiskClass(
                          transaction.risk_level
                        )}`}
                      >
                        {transaction.risk_level}
                      </span>
                    </td>
                    <td>{transaction.model_version}</td>
                    <td>
                      <button
                        className="history-view-button"
                        onClick={() =>
                          setSelectedTransaction(transaction)
                        }
                      >
                        View
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        <div className="history-pagination">
          <span>
            Page {page + 1}
          </span>

          <div>
            <button
              onClick={() => setPage((current) => Math.max(0, current - 1))}
              disabled={page === 0 || loading}
            >
              <ChevronLeft size={16} />
              Previous
            </button>

            <button
              onClick={() => setPage((current) => current + 1)}
              disabled={!hasMore || loading}
            >
              Next
              <ChevronRight size={16} />
            </button>
          </div>
        </div>
      </section>

      {selectedTransaction && (
        <div
          className="history-modal-backdrop"
          onClick={() => setSelectedTransaction(null)}
        >
          <div
            className="history-modal"
            onClick={(event) => event.stopPropagation()}
          >
            <div className="panel-heading">
              <div>
                <div className="eyebrow">TRANSACTION DETAILS</div>
                <h2>
                  Prediction #{selectedTransaction.id}
                </h2>
              </div>

              <button
                className="history-close-button"
                onClick={() => setSelectedTransaction(null)}
              >
                ×
              </button>
            </div>

            <div className="history-detail-grid">
              <div>
                <span>Transaction ID</span>
                <strong>
                  #{selectedTransaction.transaction_id}
                </strong>
              </div>

              <div>
                <span>Transaction Amount</span>
                <strong>
                  {formatAmount(selectedTransaction.amount)}
                </strong>
              </div>

              <div>
                <span>Fraud Score</span>
                <strong>
                  {formatScore(selectedTransaction.model_score)}
                </strong>
              </div>

              <div>
                <span>Risk Level</span>
                <strong>
                  {selectedTransaction.risk_level}
                </strong>
              </div>

              <div>
                <span>Transaction Time</span>
                <strong>
                  {selectedTransaction.transaction_time}
                </strong>
              </div>

              <div>
                <span>Prediction Timestamp</span>
                <strong>
                  {formatDate(selectedTransaction.predicted_at)}
                </strong>
              </div>

              <div>
                <span>Model Version</span>
                <strong>
                  {selectedTransaction.model_version}
                </strong>
              </div>

              <div>
                <span>Recommended Action</span>
                <strong>
                  {selectedTransaction.recommended_action}
                </strong>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
