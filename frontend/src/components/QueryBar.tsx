import React from "react";

interface QueryBarProps {
  query: string;
  model: string;
  onQueryChange: (value: string) => void;
  onModelChange: (value: string) => void;
  onSubmit: () => void;
  isLoading: boolean;
}

const models = ["gemma-2-2b", "gemma-3-27b", "qwen3-4b"];

const QueryBar: React.FC<QueryBarProps> = ({
  query,
  model,
  onQueryChange,
  onModelChange,
  onSubmit,
  isLoading,
}) => {
  return (
    <div className="panel subtle-grid rounded-2xl px-6 py-4 flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
      <div className="flex-1 flex flex-col gap-2">
        <label className="text-xs uppercase tracking-[0.24em] text-gray-400">
          Clinical Query
        </label>
        <input
          value={query}
          onChange={(e) => onQueryChange(e.target.value)}
          placeholder="sepsis"
          className="w-full rounded-xl bg-black/40 border border-white/10 px-4 py-3 text-lg focus:outline-none focus:border-domain"
        />
      </div>
      <div className="flex gap-4 items-end">
        <div className="flex flex-col gap-2">
          <label className="text-xs uppercase tracking-[0.24em] text-gray-400">
            Model
          </label>
          <select
            value={model}
            onChange={(e) => onModelChange(e.target.value)}
            className="rounded-xl bg-black/40 border border-white/10 px-4 py-3 text-sm focus:outline-none focus:border-llm"
          >
            {models.map((m) => (
              <option key={m} value={m}>
                {m}
              </option>
            ))}
          </select>
        </div>
        <button
          onClick={onSubmit}
          disabled={isLoading}
          className="rounded-xl bg-domain text-black font-semibold px-6 py-3 shadow-lg shadow-domain/30 hover:brightness-110 transition disabled:opacity-60"
        >
          {isLoading ? "Analyzing..." : "Analyze"}
        </button>
      </div>
    </div>
  );
};

export default QueryBar;
