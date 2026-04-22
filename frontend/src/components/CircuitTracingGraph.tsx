import { Box, Paper, Typography } from "@mui/material";
import { useMemo, useRef, useState } from "react";
import type { Alignment, GenerateResult, PipelineResult, SAEFeature } from "../types";

// ── Layout constants ────────────────────────────────────────────────────────
const NODE_W = 148;      // feature node width
const NODE_H = 48;       // feature node height (taller for 2-line label)
const NODE_GAP = 8;      // vertical gap between nodes in a column
const COL_GAP = 56;      // horizontal gap between columns
const HEADER_H = 50;     // space for column header text
const MARGIN_X = 20;
const MARGIN_BOTTOM = 24;
const TOKEN_W = 144;
const SEG_W = 172;

// ── Color helpers ───────────────────────────────────────────────────────────
function alignColor(a: Alignment | undefined) {
  if (!a) return { fill: "#F4F3EF", stroke: "#C4C2BA", accent: "#888780", dim: false };
  if (!a.aligned) return { fill: "#FCEBEB", stroke: "#A32D2D", accent: "#A32D2D", dim: false };
  if (a.similarity >= 0.75) return { fill: "#E1F5EE", stroke: "#0F6E56", accent: "#0F6E56", dim: false };
  if (a.similarity >= 0.45) return { fill: "#FAEEDA", stroke: "#854F0B", accent: "#854F0B", dim: false };
  return { fill: "#FCEBEB", stroke: "#A32D2D", accent: "#A32D2D", dim: false };
}

function segColor(score: number) {
  if (score >= 0.75) return { fill: "#E1F5EE", stroke: "#0F6E56", text: "#0F6E56" };
  if (score >= 0.45) return { fill: "#FAEEDA", stroke: "#854F0B", text: "#854F0B" };
  return { fill: "#FCEBEB", stroke: "#A32D2D", text: "#A32D2D" };
}

// Normalize activation to 0–1 within a layer column
function normalizeAct(activation: number, max: number) {
  return max > 0 ? Math.min(activation / max, 1) : 0;
}

// Parse "layer·index" display from feature
function featureShortId(feat: SAEFeature) {
  return `L${feat.layer}·${feat.index}`;
}

// ── Types ───────────────────────────────────────────────────────────────────
interface AugFeature extends SAEFeature {
  positions: Set<number>;
}

interface LayerColumn {
  layer: number;
  features: AugFeature[];
  maxAct: number;
}

interface TooltipState {
  feat: AugFeature;
  alignment: Alignment | undefined;
  svgX: number;
  svgY: number;
}

interface Props {
  generateResult: GenerateResult;
  pipelineResult: PipelineResult;
}

// ── Component ───────────────────────────────────────────────────────────────
export default function CircuitTracingGraph({ generateResult, pipelineResult }: Props) {
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [tooltip, setTooltip] = useState<TooltipState | null>(null);
  const svgRef = useRef<SVGSVGElement>(null);

  // Alignment lookup: feature_id → Alignment
  const alignmentMap = useMemo(() => {
    const map = new Map<string, Alignment>();
    for (const seg of pipelineResult.segments) {
      for (const a of seg.alignments) {
        if (!map.has(a.feature_id)) map.set(a.feature_id, a);
      }
    }
    return map;
  }, [pipelineResult.segments]);

  // feature_id → segment IDs
  const featureToSegIds = useMemo(() => {
    const map = new Map<string, number[]>();
    for (const seg of pipelineResult.segments) {
      for (const f of seg.features) {
        const arr = map.get(f.feature_id) ?? [];
        if (!arr.includes(seg.id)) arr.push(seg.id);
        map.set(f.feature_id, arr);
      }
    }
    return map;
  }, [pipelineResult.segments]);

  // Group features by layer; deduplicate by feature_id (keep max activation, collect all positions)
  const layerColumns: LayerColumn[] = useMemo(() => {
    const byLayer = new Map<number, Map<string, AugFeature>>();
    for (const token of generateResult.traced_tokens) {
      const pos = token.position ?? -1;
      for (const feat of token.features) {
        let layerMap = byLayer.get(feat.layer);
        if (!layerMap) { layerMap = new Map(); byLayer.set(feat.layer, layerMap); }
        const existing = layerMap.get(feat.feature_id);
        if (!existing) {
          layerMap.set(feat.feature_id, { ...feat, positions: new Set([pos]) });
        } else {
          existing.positions.add(pos);
          if (feat.activation > existing.activation) {
            existing.activation = feat.activation;
          }
        }
      }
    }
    return Array.from(byLayer.entries())
      .sort(([a], [b]) => a - b)
      .map(([layer, featureMap]) => {
        const features = Array.from(featureMap.values())
          .sort((a, b) => b.activation - a.activation)
          .slice(0, 8);
        const maxAct = features.reduce((m, f) => Math.max(m, f.activation), 0);
        return { layer, features, maxAct };
      });
  }, [generateResult.traced_tokens]);

  const tokens = generateResult.traced_tokens.slice(0, 16);
  const segments = pipelineResult.segments;

  // ── X positions ────────────────────────────────────────────────────────
  const tokenColX = MARGIN_X;
  const layerColXs = layerColumns.map(
    (_, i) => tokenColX + TOKEN_W + COL_GAP + i * (NODE_W + COL_GAP)
  );
  const segColX =
    layerColXs.length > 0
      ? layerColXs[layerColXs.length - 1] + NODE_W + COL_GAP
      : tokenColX + TOKEN_W + COL_GAP;
  const svgWidth = segColX + SEG_W + MARGIN_X;

  // ── Y positions ────────────────────────────────────────────────────────
  const tokenRowH = 34;
  const tokenYs = tokens.map((_, i) => HEADER_H + i * (tokenRowH + 6));

  const featureYs: number[][] = layerColumns.map((lc) =>
    lc.features.map((_, i) => HEADER_H + i * (NODE_H + NODE_GAP))
  );

  const segRowH = 48;
  const segYs = segments.map((_, i) => HEADER_H + i * (segRowH + 8));

  const maxContentH = Math.max(
    tokens.length > 0 ? tokenYs[tokens.length - 1] + tokenRowH : 0,
    ...featureYs.map((ys, ci) =>
      ys.length ? ys[ys.length - 1] + NODE_H : 0
    ),
    segments.length > 0 ? segYs[segments.length - 1] + segRowH : 0
  );
  const svgHeight = HEADER_H + maxContentH + MARGIN_BOTTOM;

  // ── Highlighted set based on selection ────────────────────────────────
  const highlighted = useMemo(() => {
    if (!selectedId) return null;
    const set = new Set<string>([selectedId]);
    // collect all positions the selected feature activates at
    const posSet = new Set<number>();
    for (const lc of layerColumns) {
      const f = lc.features.find((x) => x.feature_id === selectedId);
      if (f) f.positions.forEach((p) => posSet.add(p));
    }
    // highlight all features that share any of those positions
    for (const lc of layerColumns) {
      for (const f of lc.features) {
        for (const p of f.positions) {
          if (posSet.has(p)) { set.add(f.feature_id); break; }
        }
      }
    }
    return set;
  }, [selectedId, layerColumns]);

  const isActive = (id: string) => !highlighted || highlighted.has(id);

  // ── Tooltip helpers ────────────────────────────────────────────────────
  function showTooltip(feat: AugFeature, nodeX: number, nodeY: number) {
    setTooltip({
      feat,
      alignment: alignmentMap.get(feat.feature_id),
      svgX: nodeX,
      svgY: nodeY,
    });
  }

  const hasData = layerColumns.length > 0;

  return (
    <Paper
      sx={{
        border: "1px solid rgba(0,0,0,0.08)",
        boxShadow: "none",
        borderRadius: 3,
        overflow: "hidden",
        position: "relative",
      }}
    >
      {/* ── Panel header ──────────────────────────────────────────────── */}
      <Box
        sx={{
          px: 3,
          py: 2,
          borderBottom: "1px solid rgba(0,0,0,0.06)",
          display: "flex",
          alignItems: "flex-start",
          justifyContent: "space-between",
          gap: 3,
          bgcolor: "#FFFFFF",
        }}
      >
        <Box>
          <Typography variant="subtitle1" fontWeight={700} sx={{ letterSpacing: "-0.01em" }}>
            Circuit trace
          </Typography>
          <Typography variant="caption" color="text.secondary" sx={{ lineHeight: 1.6, display: "block" }}>
            SAE features active in the residual stream <em>while generating</em> each output token — not input tokens.
            Read left to right: <strong>completion token</strong> → features across layers → grounded output segment.
            Each node is <strong>L{"{layer}"}·{"{index}"}</strong> — hover for full label, click to highlight path.
          </Typography>
        </Box>
        {/* Legend */}
        <Box sx={{ display: "flex", gap: 2.5, flexShrink: 0, pt: 0.5, flexWrap: "wrap" }}>
          {[
            { stroke: "#0F6E56", fill: "#E1F5EE", label: "Grounded ≥0.75" },
            { stroke: "#854F0B", fill: "#FAEEDA", label: "Partial 0.45–0.74" },
            { stroke: "#A32D2D", fill: "#FCEBEB", label: "Ungrounded" },
            { stroke: "#C4C2BA", fill: "#F4F3EF", label: "No alignment" },
          ].map(({ stroke, fill, label }) => (
            <Box key={label} sx={{ display: "flex", alignItems: "center", gap: 0.75 }}>
              <Box sx={{ width: 10, height: 10, borderRadius: "2px", bgcolor: fill, border: `1.5px solid ${stroke}`, flexShrink: 0 }} />
              <Typography variant="caption" color="text.secondary" sx={{ whiteSpace: "nowrap" }}>
                {label}
              </Typography>
            </Box>
          ))}
        </Box>
      </Box>

      {/* ── SVG canvas ────────────────────────────────────────────────── */}
      <Box sx={{ overflowX: "auto", overflowY: "auto", maxHeight: 600, bgcolor: "#FAFAF7", position: "relative" }}>
        {!hasData ? (
          <Box sx={{ p: 8, textAlign: "center" }}>
            <Typography variant="body2" color="text.secondary">
              No traced features yet. Run an analysis to see the circuit.
            </Typography>
          </Box>
        ) : (
          <>
            <svg
              ref={svgRef}
              width={svgWidth}
              height={svgHeight}
              style={{ display: "block", fontFamily: "'General Sans', system-ui, sans-serif" }}
              onMouseLeave={() => setTooltip(null)}
            >
              {/* ── Column headers ──────────────────────────────────── */}
              <text x={tokenColX + TOKEN_W / 2} y={28} textAnchor="middle" fontSize={9.5} fill="#888780" fontWeight="700" letterSpacing="0.1em">
                COMPLETION TOKENS
              </text>
              {layerColumns.map((lc, i) => (
                <text key={lc.layer} x={layerColXs[i] + NODE_W / 2} y={28} textAnchor="middle" fontSize={9.5} fill="#888780" fontWeight="700" letterSpacing="0.1em">
                  LAYER {lc.layer}
                </text>
              ))}
              <text x={segColX + SEG_W / 2} y={28} textAnchor="middle" fontSize={9.5} fill="#888780" fontWeight="700" letterSpacing="0.1em">
                OUTPUT
              </text>
              <line x1={MARGIN_X} y1={36} x2={svgWidth - MARGIN_X} y2={36} stroke="rgba(0,0,0,0.06)" strokeWidth={1} />

              {/* ── Edges: tokens → first-layer features ────────────── */}
              {tokens.map((token, ti) => {
                if (layerColumns.length === 0) return null;
                const ty = tokenYs[ti] + tokenRowH / 2;
                const tx = tokenColX + TOKEN_W;
                return layerColumns[0].features.map((feat, fi) => {
                  if (!feat.positions.has(token.position ?? -1)) return null;
                  const fy = featureYs[0][fi] + NODE_H / 2;
                  const fx = layerColXs[0];
                  const mx = tx + (fx - tx) * 0.55;
                  const on = isActive(feat.feature_id);
                  return (
                    <path
                      key={`t${ti}-f${fi}`}
                      d={`M ${tx} ${ty} C ${mx} ${ty}, ${mx} ${fy}, ${fx} ${fy}`}
                      fill="none"
                      stroke={on ? "#185FA5" : "#D8D6CE"}
                      strokeWidth={on ? 1.5 : 0.7}
                      opacity={on ? 0.6 : 0.2}
                    />
                  );
                });
              })}

              {/* ── Edges: features across adjacent layers ───────────── */}
              {layerColumns.map((lc, ci) => {
                if (ci === layerColumns.length - 1) return null;
                const nextLc = layerColumns[ci + 1];
                return lc.features.map((feat, fi) =>
                  nextLc.features.map((nextFeat, nfi) => {
                    const shared = [...feat.positions].some((p) => nextFeat.positions.has(p));
                    if (!shared) return null;
                    const x1 = layerColXs[ci] + NODE_W;
                    const y1 = featureYs[ci][fi] + NODE_H / 2;
                    const x2 = layerColXs[ci + 1];
                    const y2 = featureYs[ci + 1][nfi] + NODE_H / 2;
                    const mx = x1 + (x2 - x1) * 0.5;
                    const on =
                      highlighted
                        ? highlighted.has(feat.feature_id) && highlighted.has(nextFeat.feature_id)
                        : true;
                    return (
                      <path
                        key={`${feat.feature_id}-${nextFeat.feature_id}`}
                        d={`M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}`}
                        fill="none"
                        stroke={on ? "#185FA5" : "#D8D6CE"}
                        strokeWidth={on ? 1.5 : 0.6}
                        opacity={on ? 0.55 : 0.18}
                      />
                    );
                  })
                );
              })}

              {/* ── Edges: last-layer features → output segments ─────── */}
              {layerColumns.length > 0 &&
                layerColumns[layerColumns.length - 1].features.map((feat, fi) => {
                  const segIds = featureToSegIds.get(feat.feature_id);
                  if (!segIds?.length) return null;
                  const lastCi = layerColumns.length - 1;
                  const x1 = layerColXs[lastCi] + NODE_W;
                  const y1 = featureYs[lastCi][fi] + NODE_H / 2;
                  return segIds.map((segId) => {
                    const si = segments.findIndex((s) => s.id === segId);
                    if (si < 0) return null;
                    const x2 = segColX;
                    const y2 = segYs[si] + segRowH / 2;
                    const mx = x1 + (x2 - x1) * 0.5;
                    const on = isActive(feat.feature_id);
                    return (
                      <path
                        key={`${feat.feature_id}-seg${segId}`}
                        d={`M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}`}
                        fill="none"
                        stroke={on ? "#0F6E56" : "#D8D6CE"}
                        strokeWidth={on ? 1.8 : 0.6}
                        opacity={on ? 0.65 : 0.18}
                      />
                    );
                  });
                })}

              {/* ── Completion token nodes ───────────────────────────
                    These are tokens the MODEL GENERATED (output), not
                    tokens from the prompt. SAE features activate here
                    because the model is computing these predictions.     */}
              {tokens.map((token, ti) => {
                const y = tokenYs[ti];
                const rawLabel = token.token ?? "";
                const displayLabel = rawLabel.trim() || `pos ${token.position}`;
                const pos = token.position;
                return (
                  <g key={ti} transform={`translate(${tokenColX}, ${y})`}>
                    {/* Slightly blue-tinted fill to distinguish from neutral input */}
                    <rect
                      width={TOKEN_W - 4}
                      height={tokenRowH}
                      rx={5}
                      fill="#EDF3FB"
                      stroke="#7AAAD4"
                      strokeWidth={1}
                    />
                    {/* Token text */}
                    <text
                      x={8}
                      y={tokenRowH / 2 + 4}
                      fontSize={10.5}
                      fill="#185FA5"
                      fontWeight="600"
                      fontFamily="'JetBrains Mono', 'Fira Mono', monospace"
                    >
                      {displayLabel.slice(0, 16)}
                    </text>
                    {/* Position indicator */}
                    {pos != null && (
                      <text
                        x={TOKEN_W - 10}
                        y={tokenRowH / 2 + 4}
                        textAnchor="end"
                        fontSize={8.5}
                        fill="#7AAAD4"
                        fontFamily="'JetBrains Mono', 'Fira Mono', monospace"
                      >
                        #{pos}
                      </text>
                    )}
                  </g>
                );
              })}

              {/* ── Feature nodes per layer ──────────────────────────── */}
              {layerColumns.map((lc, ci) => {
                const colX = layerColXs[ci];
                return lc.features.map((feat, fi) => {
                  const y = featureYs[ci][fi];
                  const c = alignColor(alignmentMap.get(feat.feature_id));
                  const isSelected = selectedId === feat.feature_id;
                  const on = isActive(feat.feature_id);
                  const norm = normalizeAct(feat.activation, lc.maxAct);
                  const barW = Math.round((NODE_W - 10) * norm);
                  // Short label: first ~24 chars of the label (semantically truncated)
                  const shortLabel = feat.label.length > 26 ? feat.label.slice(0, 24) + "…" : feat.label;
                  const shortId = featureShortId(feat);

                  return (
                    <g
                      key={feat.feature_id}
                      transform={`translate(${colX}, ${y})`}
                      style={{ cursor: "pointer" }}
                      onMouseEnter={() => showTooltip(feat, colX, y)}
                      onMouseLeave={() => setTooltip(null)}
                      onClick={() => setSelectedId(isSelected ? null : feat.feature_id)}
                    >
                      {/* Node body */}
                      <rect
                        width={NODE_W}
                        height={NODE_H}
                        rx={6}
                        fill={c.fill}
                        stroke={c.stroke}
                        strokeWidth={isSelected ? 2.2 : 1}
                        opacity={on ? 1 : 0.3}
                      />

                      {/* Activation bar (bottom) */}
                      <rect
                        x={5}
                        y={NODE_H - 6}
                        width={barW}
                        height={3}
                        rx={1.5}
                        fill={c.stroke}
                        opacity={on ? 0.45 : 0.2}
                      />

                      {/* L25·4717  (monospace, prominent) */}
                      <text
                        x={8}
                        y={17}
                        fontSize={11}
                        fontWeight="700"
                        fill={c.accent}
                        fontFamily="'JetBrains Mono', 'Fira Mono', monospace"
                        opacity={on ? 1 : 0.4}
                      >
                        {shortId}
                      </text>

                      {/* act value */}
                      <text
                        x={NODE_W - 6}
                        y={17}
                        textAnchor="end"
                        fontSize={9}
                        fill={c.accent}
                        opacity={on ? 0.7 : 0.3}
                        fontFamily="'JetBrains Mono', 'Fira Mono', monospace"
                      >
                        {feat.activation >= 1 ? feat.activation.toFixed(0) : feat.activation.toFixed(2)}
                      </text>

                      {/* Secondary label (italic, muted) */}
                      <text
                        x={8}
                        y={32}
                        fontSize={9.5}
                        fill="#5F5E5A"
                        opacity={on ? 0.75 : 0.25}
                        fontStyle="italic"
                      >
                        {shortLabel}
                      </text>
                    </g>
                  );
                });
              })}

              {/* ── Output segment nodes ─────────────────────────────── */}
              {segments.map((seg, si) => {
                const y = segYs[si];
                const c = segColor(seg.grounding_score);
                return (
                  <g key={seg.id} transform={`translate(${segColX}, ${y})`}>
                    <rect width={SEG_W - 4} height={segRowH} rx={6} fill={c.fill} stroke={c.stroke} strokeWidth={1} />
                    <text x={10} y={18} fontSize={10.5} fill={c.text} fontWeight="700">
                      {seg.label.slice(0, 20)}
                    </text>
                    <text x={10} y={32} fontSize={9} fill="#5F5E5A">
                      {Math.round(seg.grounding_score * 100)}% grounded
                    </text>
                    <text x={10} y={43} fontSize={8.5} fill="#888780">
                      {seg.anchor_tokens?.slice(0, 2).join(", ")}
                    </text>
                  </g>
                );
              })}
            </svg>

            {/* ── Floating tooltip ──────────────────────────────────── */}
            {tooltip && (
              <Box
                sx={{
                  position: "absolute",
                  // offset from the SVG scroll container
                  left: tooltip.svgX + NODE_W + 8,
                  top: tooltip.svgY,
                  bgcolor: "#FFFFFF",
                  border: "1px solid rgba(0,0,0,0.1)",
                  borderRadius: 2,
                  p: 2,
                  maxWidth: 300,
                  zIndex: 20,
                  boxShadow: "0 4px 16px rgba(0,0,0,0.1)",
                  pointerEvents: "none",
                }}
              >
                <Typography
                  variant="caption"
                  fontFamily="'JetBrains Mono', monospace"
                  fontWeight={700}
                  color="text.primary"
                  display="block"
                  sx={{ mb: 0.5 }}
                >
                  {featureShortId(tooltip.feat)}
                </Typography>
                <Typography
                  variant="caption"
                  color="text.secondary"
                  display="block"
                  sx={{ mb: 1, lineHeight: 1.5 }}
                >
                  {tooltip.feat.label}
                </Typography>
                <Box sx={{ display: "flex", flexDirection: "column", gap: 0.25 }}>
                  <Typography variant="caption" color="text.secondary">
                    <b>Activation:</b> {tooltip.feat.activation.toFixed(3)}
                  </Typography>
                  {tooltip.feat.neuronpedia_source_id && (
                    <Typography variant="caption" color="text.secondary">
                      <b>Source:</b> {tooltip.feat.neuronpedia_source_id}
                    </Typography>
                  )}
                  {tooltip.alignment && (
                    <Typography variant="caption" color="text.secondary">
                      <b>KG node:</b> {tooltip.alignment.kg_node_id ?? "—"} · sim{" "}
                      {tooltip.alignment.similarity.toFixed(2)} ·{" "}
                      <span style={{ color: tooltip.alignment.aligned ? "#0F6E56" : "#A32D2D" }}>
                        {tooltip.alignment.aligned ? "aligned" : "not aligned"}
                      </span>
                    </Typography>
                  )}
                  <Typography
                    variant="caption"
                    sx={{ fontFamily: "monospace", color: "text.secondary", mt: 0.5, wordBreak: "break-all" }}
                  >
                    {tooltip.feat.feature_id}
                  </Typography>
                </Box>
              </Box>
            )}
          </>
        )}
      </Box>

      {/* ── Selected feature detail bar ───────────────────────────────── */}
      {selectedId && (() => {
        let feat: AugFeature | undefined;
        for (const lc of layerColumns) {
          feat = lc.features.find((f) => f.feature_id === selectedId);
          if (feat) break;
        }
        if (!feat) return null;
        const a = alignmentMap.get(selectedId);
        const c = alignColor(a);
        return (
          <Box
            sx={{
              px: 3,
              py: 1.75,
              borderTop: "1px solid rgba(0,0,0,0.06)",
              bgcolor: "#FFFFFF",
              display: "flex",
              gap: 4,
              flexWrap: "wrap",
              alignItems: "flex-start",
            }}
          >
            <Box>
              <Typography variant="caption" color="text.secondary" display="block" gutterBottom>
                Feature ID
              </Typography>
              <Typography
                variant="body2"
                fontWeight={700}
                fontFamily="'JetBrains Mono', monospace"
                sx={{ color: c.accent }}
              >
                {featureShortId(feat)}
              </Typography>
              <Typography
                variant="caption"
                sx={{ fontFamily: "'JetBrains Mono', monospace", color: "text.secondary", wordBreak: "break-all" }}
              >
                {feat.feature_id}
              </Typography>
            </Box>
            <Box sx={{ flex: 1, minWidth: 160 }}>
              <Typography variant="caption" color="text.secondary" display="block" gutterBottom>
                Label
              </Typography>
              <Typography variant="body2" sx={{ fontStyle: "italic", color: "text.secondary" }}>
                {feat.label}
              </Typography>
              {feat.neuronpedia_source_id && (
                <Typography variant="caption" color="text.secondary" display="block" sx={{ mt: 0.5 }}>
                  Source: {feat.neuronpedia_source_id}
                </Typography>
              )}
            </Box>
            <Box>
              <Typography variant="caption" color="text.secondary" display="block" gutterBottom>
                Activation
              </Typography>
              <Typography variant="body2" fontFamily="'JetBrains Mono', monospace">
                {feat.activation.toFixed(3)}
              </Typography>
            </Box>
            {a && (
              <Box>
                <Typography variant="caption" color="text.secondary" display="block" gutterBottom>
                  KG alignment
                </Typography>
                <Typography variant="body2">
                  {a.kg_node_id ?? "—"} · {a.similarity.toFixed(2)}
                  {" "}
                  <Box
                    component="span"
                    sx={{
                      px: 0.8,
                      py: 0.2,
                      borderRadius: 1,
                      fontSize: 11,
                      fontWeight: 600,
                      bgcolor: a.aligned ? "#E1F5EE" : "#FCEBEB",
                      color: a.aligned ? "#0F6E56" : "#A32D2D",
                    }}
                  >
                    {a.aligned ? "aligned" : "not aligned"}
                  </Box>
                </Typography>
              </Box>
            )}
            <Box>
              <Typography
                variant="caption"
                sx={{ cursor: "pointer", color: "text.secondary", textDecoration: "underline" }}
                onClick={() => setSelectedId(null)}
              >
                Clear selection
              </Typography>
            </Box>
          </Box>
        );
      })()}
    </Paper>
  );
}
