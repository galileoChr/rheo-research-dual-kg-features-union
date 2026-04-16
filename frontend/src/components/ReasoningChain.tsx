import React, { useMemo } from "react";
import { PipelineResult } from "../types";

interface ReasoningChainProps {
  data: PipelineResult | null;
}

const ReasoningChain: React.FC<ReasoningChainProps> = ({ data }) => {
  const chain = useMemo(() => {
    if (!data) return [];
    const nodes = data.domain_subgraph.nodes;
    const edgeMap = new Map(
      data.domain_subgraph.edges.map((edge) => [`${edge.source}-${edge.target}`, edge.relation])
    );
    return data.grounded_path.map((id) => {
      const node = nodes.find((n) => n.id === id);
      return { id, label: node?.label ?? id };
    });
  }, [data]);

  if (!data) {
    return (
      <div className="panel rounded-3xl p-6 text-gray-400">
        Run a query to see the grounded reasoning chain.
      </div>
    );
  }

  return (
    <div className="panel rounded-3xl p-6">
      <div className="text-xs uppercase tracking-[0.3em] text-gray-400">Verified Path</div>
      <div className="mt-4 flex flex-col gap-3">
        {chain.map((node, index) => (
          <div key={node.id} className="flex items-center gap-3">
            <div className="h-3 w-3 rounded-full bg-union" />
            <div>
              <div className="text-sm text-white">{node.label}</div>
              <div className="text-[11px] text-gray-500 font-mono">{node.id}</div>
            </div>
            {index < chain.length - 1 && <div className="text-gray-500 text-sm">→</div>}
          </div>
        ))}
      </div>
    </div>
  );
};

export default ReasoningChain;
