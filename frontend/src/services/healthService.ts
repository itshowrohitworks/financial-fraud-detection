import api from "./api";

export interface HealthResponse {
  [key: string]: unknown;
}

export const checkBackendHealth = async (): Promise<HealthResponse> => {
  const response = await api.get("/health/");
  return response.data;
};