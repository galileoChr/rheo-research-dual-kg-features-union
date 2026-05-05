import { Box, Tooltip, Typography } from "@mui/material";
import { useState } from "react";
import type { ChainEvalDetail, ReasoningChain } from "../types";
import { useRheoTheme } from "../hooks/useRheoTheme";

const TAG_COLORS: Record<string, string> = {
  disorder: "#e15759",
  finding: "#4e79a7",
  body_structure: "#59a14f",
  organism: "#f28e2b",
  substance: "#17becf",
  procedure: "#9c755f",
  morphologic_abnormality: "#edc948",
  qualifier_value: "#bab0ac",
  unknown: "#d3d3d3",
};

const NODE_W = 130;
const NODE_H = 38;
const ARROW_W = 80;
const PAD_X = 16;
const PAD_TOP = 40;
const PAD_BOT = 36;

function truncate(s: string, n = 18) {
  return s.length > n ? s.slice(0, n - 1) + "…" : s;
}

function QualityBadge({ score }: { score: number }) {
  const pct = Math.round(score * 100);
  const bg   = pct >= 70 ? "#e1f5ee" : pct >= 40 ? "#faeeda" : "#fcebeb";
  const col  = pct >= 70 ? "#0f6e56" : pct >= 40 ? "#854f0b" : "#a32d2d";
  return (
    <Box sx={{ px: 1, py: 0.25, borderRadius: 1, fontSize: 10, fontWeight: 700, bgcolor: bg, color: col }}>
      {pct}% quality
    </Box>
  );
}

function FaBadge({ rate }: { rate: number }) {
  const pct = Math.round(rate * 100);
  const bg  = pct >= 80 ? "#e1f5ee" : pct >= 50 ? "#faeeda" : "#fcebeb";
  const col = pct >= 80 ? "#0f6e56" : pct >= 50 ? "#854f0b" : "#a32d2d";
  return (
    <Box sx={{ px: 1, py: 0.25, borderRadius: 1, fontSize: 10, fontWeight: 600, bgcolor: bg, color: col }}>
      FA {pct}%
    </Box>
  );
}

function CoherenceBadge({ coherent, explanation }: { coherent: boolean; explanation: string }) {
  const bg  = coherent ? "#e1f5ee" : "#fcebeb";
  const col = coherent ? "#0f6e56" : "#a32d2d";
  return (
    <Tooltip title={explanation} placement="top" arrow>
      <Box sx={{ px: 1, py: 0.25, borderRadius: 1, fontSize: 10, fontWeight: 600, bgcolor: bg, color: col, cursor: "help" }}>
        {coherent ? "✓ coherent" : "✗ incoherent"}
      </Box>
    </Tooltip>
  );
}

interface ChainFlowProps {
  chain: ReasoningChain;
  index: number;
  evalDetail?: ChainEvalDetail;
}

export function ChainFlow({ chain, index, evalDetail }: ChainFlowProps) {
  const palette = useRheoTheme();
  const [hoveredEdge, setHoveredEdge] = useState<number | null>(null);

  const n = chain.chain.length;
  const totalW = PAD_X * 2 + n * NODE_W + (n - 1) * ARROW_W;
  const totalH = PAD_TOP + NODE_H + PAD_BOT;

  const nodeX = (i: number) => PAD_X + i * (NODE_W + ARROW_W);
  const nodeY = PAD_TOP;
  const midY = nodeY + NODE_H / 2;

  const coveragePct = Math.round(chain.motif_coverage * 100);
  const provPct = Math.round(chain.provenance_completeness * 100);

  const motifForEdge = (i: number) =>
    chain.matched_motifs.find((m) => m.edge_indices.includes(i));

  return (
    <Box sx={{ border: `1px solid ${palette.border}`, borderRadius: 2, bgcolor: "background.paper", p: 2 }}>
      {/* Header row */}
      <Box sx={{ display: "flex", alignItems: "center", gap: 1, mb: 1.5, flexWrap: "wrap" }}>
        <Typography variant="caption" sx={{ fontWeight: 700, color: "text.secondary", fontSize: 11 }}>
          Chain {index + 1}
        </Typography>

        {/* Eval badges — shown when Gemini evaluation is available */}
        {evalDetail && (
          <>
            <QualityBadge score={evalDetail.quality_score} />
            <FaBadge rate={evalDetail.evaluation.factual_accuracy_rate} />
            <CoherenceBadge
              coherent={evalDetail.evaluation.clinical_coherence}
              explanation={evalDetail.evaluation.coherence_explanation}
            />
            {evalDetail.evaluation.missing_steps.length > 0 && (
              <Tooltip
                title={`Missing: ${evalDetail.evaluation.missing_steps.join(", ")}`}
                placement="top"
                arrow
              >
                <Box sx={{ px: 1, py: 0.25, borderRadius: 1, fontSize: 10, fontWeight: 600, bgcolor: "#f1efe8", color: "#5f5e5a", cursor: "help" }}>
                  {evalDetail.evaluation.missing_steps.length} missing step{evalDetail.evaluation.missing_steps.length > 1 ? "s" : ""}
                </Box>
              </Tooltip>
            )}
          </>
        )}

        {/* Motif / provenance badges — shown when no eval or always */}
        {!evalDetail && (
          <>
            <Box sx={{ px: 1, py: 0.25, borderRadius: 1, fontSize: 10, fontWeight: 600, bgcolor: coveragePct === 100 ? "#e1f5ee" : coveragePct > 0 ? "#faeeda" : "#fcebeb", color: coveragePct === 100 ? "#0f6e56" : coveragePct > 0 ? "#854f0b" : "#a32d2d" }}>
              {coveragePct}% motif coverage
            </Box>
            <Box sx={{ px: 1, py: 0.25, borderRadius: 1, fontSize: 10, fontWeight: 600, bgcolor: provPct === 100 ? "#e1f5ee" : "#f1efe8", color: provPct === 100 ? "#0f6e56" : "#5f5e5a" }}>
              {provPct}% document evidence
            </Box>
          </>
        )}
      </Box>

      {/* SVG Chain */}
      <Box sx={{ overflowX: "auto" }}>
        <svg width={totalW} height={totalH} viewBox={`0 0 ${totalW} ${totalH}`} style={{ display: "block" }}>
          {/* Edges */}
          {chain.edges.map((edge, i) => {
            const x1 = nodeX(i) + NODE_W;
            const x2 = nodeX(i + 1);
            const xMid = (x1 + x2) / 2;
            const motif = motifForEdge(i);
            const isDoc = edge.source_db === "document";

            const stepPass = evalDetail?.evaluation.factual_accuracy[i];
            const edgeColor = evalDetail
              ? stepPass === true ? "#2ca02c" : stepPass === false ? "#d62728" : "#888"
              : isDoc ? "#333" : "#aaa";

            const isHovered = hoveredEdge === i;

            return (
              <g key={i} onMouseEnter={() => setHoveredEdge(i)} onMouseLeave={() => setHoveredEdge(null)} style={{ cursor: "pointer" }}>
                <line x1={x1} y1={midY} x2={x2 - 8} y2={midY} stroke={edgeColor} strokeWidth={isHovered ? 2.5 : 1.5} strokeOpacity={0.85} />
                <polygon points={`${x2 - 8},${midY - 5} ${x2},${midY} ${x2 - 8},${midY + 5}`} fill={edgeColor} opacity={0.85} />
                <text x={xMid} y={nodeY - 6} textAnchor="middle" fontSize={9.5} fontWeight="600" fill={edgeColor}>{edge.rel_type}</text>
                <text x={xMid} y={nodeY + NODE_H + 14} textAnchor="middle" fontSize={8.5} fill={isDoc ? "#0f6e56" : "#aaa"}>
                  {isDoc ? `doc·${edge.passage_id}` : "snomed"}
                </text>
                <text x={xMid} y={nodeY + NODE_H + 26} textAnchor="middle" fontSize={8} fill={motif ? "#2ca02c" : "#d62728"} fontStyle="italic">
                  {motif ? motif.motif_id : "unmatched"}
                </text>
              </g>
            );
          })}

          {/* Nodes */}
          {chain.chain.map((term, i) => {
            const tag = i < chain.edges.length
              ? chain.edges[i].source_tag
              : chain.edges[chain.edges.length - 1].target_tag;
            const color = TAG_COLORS[tag] ?? TAG_COLORS.unknown;

            return (
              <Tooltip key={i} title={`${term} [${tag}]`} placement="top">
                <g>
                  <rect x={nodeX(i)} y={nodeY} width={NODE_W} height={NODE_H} rx={8} fill={color} fillOpacity={0.18} stroke={color} strokeWidth={1.5} strokeOpacity={0.7} />
                  <text x={nodeX(i) + NODE_W / 2} y={nodeY + NODE_H / 2 - 5} textAnchor="middle" fontSize={9.5} fontWeight="600" fill={color}>
                    {truncate(term, 17)}
                  </text>
                  <text x={nodeX(i) + NODE_W / 2} y={nodeY + NODE_H / 2 + 8} textAnchor="middle" fontSize={8} fill={color} opacity={0.8}>
                    [{tag}]
                  </text>
                </g>
              </Tooltip>
            );
          })}
        </svg>
      </Box>

      {/* Edge evidence on hover */}
      {hoveredEdge !== null && chain.edges[hoveredEdge] && (
        <Box sx={{ mt: 1, p: 1.5, borderRadius: 1.5, bgcolor: palette.border, border: `1px solid ${palette.border}` }}>
          <Typography variant="caption" sx={{ fontFamily: "monospace", display: "block", color: "text.secondary" }}>
            Evidence: "{chain.edges[hoveredEdge].evidence?.slice(0, 140)}"
          </Typography>
        </Box>
      )}
    </Box>
  );
}
