import { KGSubgraph, PipelineResult, QueryRequest } from "./types";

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

export async function fetchSubgraph(center: string, hops = 2): Promise<KGSubgraph> {
  const resp = await fetch(`${API_URL}/api/kg/subgraph?center=${center}&hops=${hops}`);
  if (!resp.ok) {
    throw new Error(`Subgraph request failed: ${resp.status}`);
  }
  return (await resp.json()) as KGSubgraph;
}
