import api from "./api";

// -------------------------
// Request Types
// -------------------------

export interface TransactionInput {
  Time: number;
  Amount: number;
  [key: `V${number}`]: number;
}

export interface BatchPredictionRequest {
  transactions: TransactionInput[];
}

// -------------------------
// Response Types
// -------------------------

export interface PredictionResponse {
  fraud_probability: number;
  fraud_percentage: number;
  risk_level: string;
  recommended_action: string;
}

export interface BatchPredictionResponse {
  predictions: PredictionResponse[];
  total_transactions: number;
}

export interface PredictionHistoryItem {
  id: number;
  transaction_id: number;
  transaction_time: number;
  amount: number;
  model_score: number;
  risk_level: string;
  recommended_action: string;
  model_version: string;
  predicted_at: string;
}

// -------------------------
// API Functions
// -------------------------

export const predictTransaction = async (
  transaction: TransactionInput
): Promise<PredictionResponse> => {
  const response = await api.post<PredictionResponse>(
    "/predict/",
    transaction
  );

  return response.data;
};

export const predictBatch = async (
  transactions: TransactionInput[]
): Promise<BatchPredictionResponse> => {
  const response = await api.post<BatchPredictionResponse>(
    "/predict/batch",
    { transactions }
  );

  return response.data;
};

export const getPredictionHistory = async (
  limit = 20,
  offset = 0,
  riskLevel?: string,
  modelVersion?: string
): Promise<PredictionHistoryItem[]> => {
  const response = await api.get<PredictionHistoryItem[]>(
    "/predict/history",
    {
      params: {
        limit,
        offset,
        risk_level: riskLevel,
        model_version: modelVersion,
      },
    }
  );

  return response.data;
};

export const getPredictionById = async (
  predictionId: number
): Promise<PredictionHistoryItem> => {
  const response = await api.get<PredictionHistoryItem>(
    `/predict/history/${predictionId}`
  );

  return response.data;
};