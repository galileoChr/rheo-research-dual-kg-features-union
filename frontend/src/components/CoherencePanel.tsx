import React, { useMemo } from "react";
import { PipelineResult } from "../types";

interface CoherencePanelProps {
  data: PipelineResult | null;
}

const CoherencePanel: React.FC<CoherencePanelProps> = ({ data }) => {
  const score = data?.coherence_score ?? 0;
  const color =
    score > 0.75 ? "bg-domain shadow-glowTeal" : score < 0.4 ? "bg-danger shadow-glowRed" : "bg-union shadow-glowAmber";

  const rows = useMemo(() => {
    if (!data) return [];
    const alignMap = new Map(data.alignments.map((a) => [a.feature_id, a]));
    return data.features
      .map((feature) => ({
        feature,
        alignment: alignMap.get(feature.feature_id),
      }))
      .sort((a, b) => (b.alignment?.similarity_score || 0) - (a.alignment?.similarity_score || 0));
  }, [data]);

  return (
    <div className="panel rounded-3xl p-6 flex flex-col gap-6">
      <div className="flex items-center justify-between">
        <div>
          <div className="text-xs uppercase tracking-[0.3em] text-gray-400">Coherence</div>
          <div className="text-4xl font-semibold mt-2">{score.toFixed(2)}</div>
        </div>
        <div className={`h-16 w-16 rounded-2xl ${color}`} />
      </div>
      <div className="h-2 w-full rounded-full bg-white/10 overflow-hidden">
        <div className={`h-full ${color}`} style={{ width: `${Math.min(score * 100, 100)}%` }} />
      </div>
      <div className="text-sm text-gray-300">Feature alignment breakdown</div>
      <div className="overflow-auto max-h-72">
        <table className="w-full text-xs border-collapse">
          <thead className="text-gray-400 uppercase tracking-[0.18em]">
            <tr>
              <th className="text-left py-2">Feature</th>
              <th className="text-left py-2">Aligned Node</th>
              <th className="text-right py-2">Similarity</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(({ feature, alignment }) => (
              <tr key={feature.feature_id} className="border-t border-white/5">
                <td className="py-2 pr-4">
                  <div className="font-mono text-[11px] text-gray-400">{feature.feature_id}</div>
                  <div className="text-white">{feature.label}</div>
                </td>
                <td className="py-2">
                  <div className="text-gray-300">
                    {alignment?.aligned ? alignment.kg_node_id : "Unaligned"}
                  </div>
                </td>
                <td className="py-2 text-right font-mono">
                  {alignment ? alignment.similarity_score.toFixed(2) : "--"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};

export default CoherencePanel;
