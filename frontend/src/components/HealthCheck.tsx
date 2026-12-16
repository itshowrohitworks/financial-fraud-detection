
import { useEffect, useState } from "react";
import { checkBackendHealth } from "../services/healthService";

type ConnectionStatus = "checking" | "connected" | "disconnected";

export default function HealthCheck() {
  const [status, setStatus] = useState<ConnectionStatus>("checking");
  const [message, setMessage] = useState("Connecting to FastAPI...");

  const checkConnection = async () => {
    setStatus("checking");
    setMessage("Connecting to FastAPI...");

    try {
      const data = await checkBackendHealth();

      setStatus("connected");
      setMessage(
        typeof data.message === "string"
          ? data.message
          : "FastAPI connection successful."
      );
    } catch (error) {
      console.error("Backend connection failed:", error);
      setStatus("disconnected");
      setMessage("Unable to connect to FastAPI. Check the backend server.");
    }
  };

  useEffect(() => {
    void checkConnection();
  }, []);

  const statusColors = {
    checking: "#d97706",
    connected: "#16a34a",
    disconnected: "#dc2626",
  };

  return (
    <div
      style={{
        padding: "16px",
        borderRadius: "10px",
        border: `1px solid ${statusColors[status]}`,
        margin: "20px",
      }}
    >
      <h3>Backend Connection</h3>

      <p style={{ color: statusColors[status] }}>
        Status: {status.toUpperCase()}
      </p>

      <p>{message}</p>

      <button onClick={() => void checkConnection()}>
        Retry Connection
      </button>
    </div>
  );
}