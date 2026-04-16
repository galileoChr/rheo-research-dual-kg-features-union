import { PipelineResult, QueryRequest } from "./types";

const API_URL = import.meta.env.VITE_API_URL || "";

export async function analyzePrompt(payload: QueryRequest): Promise<PipelineResult> {
  const resp = await fetch(`${API_URL}/api/analyze`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) {
    throw new Error(`Request failed: ${resp.status}`);
  }
  return (await resp.json()) as PipelineResult;
}
