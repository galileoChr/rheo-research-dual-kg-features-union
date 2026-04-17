import type { GenerateResult, PipelineResult } from "./types";

const BASE_URL = import.meta.env.VITE_MODAL_URL;

if (!BASE_URL) {
  // eslint-disable-next-line no-console
  console.warn("VITE_MODAL_URL is not set. Set it in .env");
}

export async function generate(prompt: string, topK = 12): Promise<GenerateResult> {
  const res = await fetch(`${BASE_URL}/generate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt, top_k: topK })
  });
  if (!res.ok) {
    throw new Error(`Generate failed: ${res.status}`);
  }
  return res.json();
}

export async function ground(payload: GenerateResult): Promise<PipelineResult> {
  const res = await fetch(`${BASE_URL}/ground`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });
  if (!res.ok) {
    throw new Error(`Ground failed: ${res.status}`);
  }
  return res.json();
}

