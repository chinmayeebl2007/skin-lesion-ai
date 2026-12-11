export const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000").replace(/\/+$/, "");

export async function requestJson(path, options) {
  const response = await fetch(API_BASE_URL + path, options);
  const data = await response.json().catch(() => null);
  if (!response.ok || data === null) {
    const message = typeof data?.detail === "string" ? data.detail : `Request failed (${response.status}).`;
    const error = new Error(message);
    error.status = response.status;
    throw error;
  }
  return data;
}
