import React from "react";
import { GraphNode } from "../types";

interface NodeTooltipProps {
  node: GraphNode | null;
  position: { x: number; y: number } | null;
}

const NodeTooltip: React.FC<NodeTooltipProps> = ({ node, position }) => {
  if (!node || !position) return null;

  return (
    <div
      className="pointer-events-none absolute z-20 max-w-xs rounded-xl border border-white/10 bg-black/80 p-3 text-xs text-gray-200 shadow-xl"
      style={{ left: position.x + 12, top: position.y + 12 }}
    >
      <div className="font-semibold text-sm text-white">{node.label}</div>
      <div className="text-[10px] uppercase tracking-[0.2em] text-gray-400">
        {node.group}
      </div>
      {node.meta &&
        Object.entries(node.meta).map(([key, value]) => (
          <div key={key} className="mt-1 text-gray-300">
            <span className="text-gray-500">{key}:</span>{" "}
            <span className="font-mono">{String(value)}</span>
          </div>
        ))}
    </div>
  );
};

export default NodeTooltip;
