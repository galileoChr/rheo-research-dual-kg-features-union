import { useCallback, useState } from "react";
import { analyzePrompt } from "../api";
import { PipelineResult, QueryRequest } from "../types";

export type GroundingStatus = "idle" | "loading" | "success" | "error";

export const useGrounding = () => {
  const [status, setStatus] = useState<GroundingStatus>("idle");
  const [data, setData] = useState<PipelineResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const run = useCallback(async (payload: QueryRequest) => {
    setStatus("loading");
    setError(null);
    try {
      const result = await analyzePrompt(payload);
      setData(result);
      setStatus("success");
    } catch (err) {
      setStatus("error");
      setError(err instanceof Error ? err.message : "Unknown error");
    }
  }, []);

  return { status, data, error, run };
};
