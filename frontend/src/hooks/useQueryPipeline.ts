import { useCallback, useState } from "react";
import { PipelineResult } from "../types";

export type QueryStatus = "idle" | "loading" | "error" | "success";

export interface QueryParams {
  query: string;
  model: string;
  threshold: number;
  top_k: number;
}

export const useQueryPipeline = () => {
  const [status, setStatus] = useState<QueryStatus>("idle");
  const [data, setData] = useState<PipelineResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const runQuery = useCallback(async (params: QueryParams) => {
    setStatus("loading");
    setError(null);
    try {
      const resp = await fetch("/api/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(params),
      });
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status}`);
      }
      const json = (await resp.json()) as PipelineResult;
      setData(json);
      setStatus("success");
    } catch (err) {
      setStatus("error");
      setError(err instanceof Error ? err.message : "Unknown error");
    }
  }, []);

  return { status, data, error, runQuery };
};
