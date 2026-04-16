import React, { useMemo, useState } from "react";
import QueryBar from "./components/QueryBar";
import GraphVisualization from "./components/GraphVisualization";
import CoherencePanel from "./components/CoherencePanel";
import ReasoningChain from "./components/ReasoningChain";
import { GraphNode } from "./types";
import { useQueryPipeline } from "./hooks/useQueryPipeline";

const App: React.FC = () => {
  const [query, setQuery] = useState("sepsis");
  const [model, setModel] = useState("gemma-2-2b");
  const [threshold] = useState(0.45);
  const [topK] = useState(15);
  const [selectedNode, setSelectedNode] = useState<GraphNode | null>(null);
  const [collapsed, setCollapsed] = useState(false);

  const { status, data, error, runQuery } = useQueryPipeline();

  const coherenceStatus = useMemo(() => {
    if (!data) return "Run analysis to compute coherence.";
    if (data.coherence_score > 0.75) return "High coherence — reasoning is tightly grounded.";
    if (data.coherence_score < 0.4) return "Low coherence — features scatter across the ontology.";
    return "Moderate coherence — partial alignment.";
  }, [data]);

  return (
    <div className="min-h-screen px-6 py-8 text-white">
      <div className="max-w-[1400px] mx-auto flex flex-col gap-8">
        <header className="flex flex-col gap-4">
          <div>
            <div className="text-xs uppercase tracking-[0.4em] text-gray-400">
              Dual-KG Mechanistic Explainability Demo
            </div>
            <h1 className="text-3xl font-semibold mt-2">Clinical Reasoning Trace Analyzer</h1>
            <p className="text-gray-400 mt-2 max-w-2xl">
              Align SAE features with a sepsis-focused medical knowledge graph to assess grounding,
              coherence, and noise.
            </p>
          </div>
          <QueryBar
            query={query}
            model={model}
            onQueryChange={setQuery}
            onModelChange={setModel}
            onSubmit={() => runQuery({ query, model, threshold, top_k: topK })}
            isLoading={status === "loading"}
          />
        </header>

        <section className="grid grid-cols-1 lg:grid-cols-[3fr_1fr] gap-6 items-start">
          <div className="flex flex-col gap-4">
            <GraphVisualization data={data} onSelectNode={setSelectedNode} />
            {error && (
              <div className="text-sm text-danger">Pipeline error: {error}</div>
            )}
          </div>
          <div className="panel rounded-3xl p-6 space-y-4">
            <div className="text-xs uppercase tracking-[0.3em] text-gray-400">Node Detail</div>
            {selectedNode ? (
              <div className="space-y-3">
                <div className="text-lg font-semibold">{selectedNode.label}</div>
                <div className="text-xs uppercase tracking-[0.2em] text-gray-500">
                  {selectedNode.group}
                </div>
                {selectedNode.meta &&
                  Object.entries(selectedNode.meta).map(([key, value]) => (
                    <div key={key} className="text-sm text-gray-300">
                      <span className="text-gray-500">{key}:</span>{" "}
                      <span className="font-mono">{String(value)}</span>
                    </div>
                  ))}
              </div>
            ) : (
              <div className="text-sm text-gray-400">Click a node to inspect its metadata.</div>
            )}
            <div className="pt-4 border-t border-white/10 text-sm text-gray-400">
              {coherenceStatus}
            </div>
          </div>
        </section>

        <section>
          <div className="flex items-center justify-between mb-4">
            <div className="text-xs uppercase tracking-[0.3em] text-gray-400">Evidence Panel</div>
            <button
              onClick={() => setCollapsed((prev) => !prev)}
              className="text-xs uppercase tracking-[0.2em] text-gray-400 hover:text-white"
            >
              {collapsed ? "Expand" : "Collapse"}
            </button>
          </div>
          {!collapsed && (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <CoherencePanel data={data} />
              <ReasoningChain data={data} />
            </div>
          )}
        </section>
      </div>
    </div>
  );
};

export default App;
