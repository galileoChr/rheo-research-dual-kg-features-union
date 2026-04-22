import { useCallback, useState } from "react";
import type { GenerateResult, PipelineResult } from "../types";

export interface HistoryEntry {
  id: string;
  prompt: string;
  generateResult: GenerateResult;
  pipelineResult: PipelineResult;
  timestamp: string;
  model_used?: string;
}

const STORAGE_KEY = "rheo_analysis_history";
const MAX_ENTRIES = 20;

function readStorage(): HistoryEntry[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    return raw ? (JSON.parse(raw) as HistoryEntry[]) : [];
  } catch {
    return [];
  }
}

function writeStorage(entries: HistoryEntry[]) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(entries));
  } catch {
    // If quota exceeded, drop oldest half and retry once
    const trimmed = entries.slice(0, Math.floor(entries.length / 2));
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(trimmed)); } catch { /* give up */ }
  }
}

export function useAnalysisHistory() {
  const [history, setHistory] = useState<HistoryEntry[]>(readStorage);

  const addEntry = useCallback(
    (prompt: string, generateResult: GenerateResult, pipelineResult: PipelineResult) => {
      setHistory((prev) => {
        // Replace any existing entry with the exact same prompt so reruns update in-place
        const deduped = prev.filter((e) => e.prompt.trim() !== prompt.trim());
        const entry: HistoryEntry = {
          id: crypto.randomUUID(),
          prompt: prompt.trim(),
          generateResult,
          pipelineResult,
          timestamp: new Date().toISOString(),
          model_used: pipelineResult.model_used ?? generateResult.model_used,
        };
        const next = [entry, ...deduped].slice(0, MAX_ENTRIES);
        writeStorage(next);
        return next;
      });
    },
    []
  );

  const removeEntry = useCallback((id: string) => {
    setHistory((prev) => {
      const next = prev.filter((e) => e.id !== id);
      writeStorage(next);
      return next;
    });
  }, []);

  const clearAll = useCallback(() => {
    localStorage.removeItem(STORAGE_KEY);
    setHistory([]);
  }, []);

  /** Returns a cached entry for this exact prompt, or undefined on miss. */
  const findCached = useCallback(
    (prompt: string): HistoryEntry | undefined =>
      history.find((e) => e.prompt.trim() === prompt.trim()),
    [history]
  );

  return { history, addEntry, removeEntry, clearAll, findCached };
}
