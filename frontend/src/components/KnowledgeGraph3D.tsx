import { Box, Chip, Typography, useTheme } from "@mui/material";
import { useEffect, useMemo, useRef, useState } from "react";
import type { LinkedTriple, ReasoningChain } from "../types";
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
  unknown: "#888888",
};

interface Node3D {
  id: string;
  label: string;
  semantic_type: string;
  sctid: string | null;
  in_chain: boolean;
}

interface Link3D {
  source: string | Node3D;
  target: string | Node3D;
  predicate: string;
  in_chain: boolean;
}

interface KnowledgeGraph3DProps {
  triples: LinkedTriple[];
  chains: ReasoningChain[];
}

function nodeId(n: string | Node3D): string {
  return typeof n === "string" ? n : n.id;
}

function hexWithAlpha(hex: string, alpha: number): string {
  const r = parseInt(hex.slice(1, 3), 16);
  const g = parseInt(hex.slice(3, 5), 16);
  const b = parseInt(hex.slice(5, 7), 16);
  return `rgba(${r},${g},${b},${alpha})`;
}

export function KnowledgeGraph3D({ triples, chains }: KnowledgeGraph3DProps) {
  const palette = useRheoTheme();
  const theme = useTheme();
  const isDark = theme.palette.mode === "dark";

  const mountRef = useRef<HTMLDivElement>(null);
  const graphRef = useRef<any>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const isDarkRef = useRef(isDark);
  const selectedLinkRef = useRef<string | null>(null);

  const [filter, setFilter] = useState<"all" | "chains">("all");
  const [dims, setDims] = useState({ w: 800, h: 520 });
  const [selectedLinkKey, setSelectedLinkKey] = useState<string | null>(null);

  // Keep isDarkRef in sync so graph accessors always read the latest value
  useEffect(() => {
    isDarkRef.current = isDark;
    if (graphRef.current) {
      const bg = isDark ? "#111318" : "#f0f4f8";
      graphRef.current.backgroundColor(bg);
      graphRef.current.refresh();
    }
  }, [isDark]);

  const chainNodeIds = useMemo(() => {
    const s = new Set<string>();
    for (const c of chains) for (const id of c.node_ids) s.add(id);
    return s;
  }, [chains]);

  const chainLinkKeys = useMemo(() => {
    const s = new Set<string>();
    for (const c of chains) for (const e of c.edges) s.add(`${e.source}|${e.target}`);
    return s;
  }, [chains]);

  const { nodes, links } = useMemo(() => {
    const nodeMap = new Map<string, Node3D>();
    const links: Link3D[] = [];

    const addNode = (id: string | null, label: string, type: string, sctid: string | null) => {
      const key = id ?? label.toLowerCase().trim();
      if (!nodeMap.has(key)) {
        nodeMap.set(key, { id: key, label, semantic_type: type, sctid, in_chain: chainNodeIds.has(key) });
      }
    };

    for (const t of triples) {
      const srcId = t.subject_sctid ?? t.subject.toLowerCase().trim();
      const tgtId = t.object_sctid ?? t.object.toLowerCase().trim();
      addNode(srcId, t.subject, t.subject_type, t.subject_sctid);
      addNode(tgtId, t.object, t.object_type, t.object_sctid);
      links.push({ source: srcId, target: tgtId, predicate: t.predicate, in_chain: chainLinkKeys.has(`${srcId}|${tgtId}`) });
    }

    return { nodes: Array.from(nodeMap.values()), links };
  }, [triples, chainNodeIds, chainLinkKeys]);

  const graphData = useMemo(() => {
    if (filter === "chains") {
      return { nodes: nodes.filter((n) => n.in_chain), links: links.filter((l) => l.in_chain) };
    }
    return { nodes, links };
  }, [nodes, links, filter]);

  // Mount graph once
  useEffect(() => {
    if (!mountRef.current) return;
    let cancelled = false;

    import("3d-force-graph").then(({ default: ForceGraph3D }) => {
      if (cancelled || !mountRef.current) return;

      const bg = isDarkRef.current ? "#111318" : "#f0f4f8";

      const graph = (ForceGraph3D as any)()(mountRef.current)
        .backgroundColor(bg)
        .nodeId("id")
        .nodeLabel((n: Node3D) => `${n.label} [${n.semantic_type}]`)
        .nodeColor((n: Node3D) => {
          const base = TAG_COLORS[n.semantic_type] ?? TAG_COLORS.unknown;
          return n.in_chain ? base : hexWithAlpha(base, isDarkRef.current ? 0.35 : 0.5);
        })
        .nodeVal((n: Node3D) => (n.in_chain ? 6 : 3))
        .linkColor((l: Link3D) => {
          const key = `${nodeId(l.source)}|${nodeId(l.target)}`;
          if (key === selectedLinkRef.current) return "#f5a623";
          if ((l as Link3D).in_chain) return isDarkRef.current ? "#e0e0e0" : "#444444";
          return isDarkRef.current ? "rgba(255,255,255,0.1)" : "rgba(0,0,0,0.08)";
        })
        .linkWidth((l: Link3D) => {
          const key = `${nodeId(l.source)}|${nodeId(l.target)}`;
          if (key === selectedLinkRef.current) return 4;
          return (l as Link3D).in_chain ? 2 : 0.5;
        })
        .linkLabel((l: Link3D) => (l as Link3D).predicate)
        .linkDirectionalArrowLength(4)
        .linkDirectionalArrowRelPos(1)
        .linkDirectionalParticles((l: Link3D) => ((l as Link3D).in_chain ? 3 : 0))
        .linkDirectionalParticleSpeed(0.005)
        .linkDirectionalParticleColor(() => isDarkRef.current ? "#ffffff" : "#555555")
        .cooldownTicks(120)
        .d3AlphaDecay(0.025)
        .d3VelocityDecay(0.3)
        .graphData(graphData);

      graphRef.current = graph;
    });

    return () => {
      cancelled = true;
      if (graphRef.current?._destructor) graphRef.current._destructor();
      graphRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Update graphData when filter changes
  useEffect(() => {
    if (!graphRef.current) return;
    graphRef.current.graphData(graphData);
  }, [graphData]);

  // Sync canvas size on container resize
  useEffect(() => {
    if (!containerRef.current) return;
    const obs = new ResizeObserver((entries) => {
      const { width } = entries[0].contentRect;
      const h = Math.min(560, Math.max(360, width * 0.65));
      setDims({ w: width, h });
      if (graphRef.current) graphRef.current.width(width).height(h);
    });
    obs.observe(containerRef.current);
    return () => obs.disconnect();
  }, []);

  useEffect(() => {
    if (graphRef.current) graphRef.current.width(dims.w).height(dims.h);
  }, [dims]);

  // Focus camera on a specific edge and highlight it
  function focusLink(srcId: string, tgtId: string) {
    if (!graphRef.current) return;
    const { nodes: simNodes } = graphRef.current.graphData();
    const src = simNodes.find((n: any) => n.id === srcId);
    const tgt = simNodes.find((n: any) => n.id === tgtId);
    if (!src || !tgt || src.x === undefined) return;
    const mx = (src.x + tgt.x) / 2;
    const my = (src.y + tgt.y) / 2;
    const mz = (src.z + tgt.z) / 2;
    graphRef.current.cameraPosition(
      { x: mx + 180, y: my + 80, z: mz + 220 },
      { x: mx, y: my, z: mz },
      800
    );
  }

  function handleLinkClick(srcId: string, tgtId: string) {
    const key = `${srcId}|${tgtId}`;
    const next = selectedLinkRef.current === key ? null : key;
    selectedLinkRef.current = next;
    setSelectedLinkKey(next);
    graphRef.current?.refresh();
    if (next) focusLink(srcId, tgtId);
  }

  const chainNodeCount = nodes.filter((n) => n.in_chain).length;

  const bg = isDark ? "#111318" : "#f0f4f8";
  const panelBg = isDark ? "#16191f" : "#f8fafc";
  const panelBorder = isDark ? "rgba(255,255,255,0.08)" : "rgba(0,0,0,0.08)";

  return (
    <Box>
      {/* Controls */}
      <Box sx={{ display: "flex", gap: 1.5, mb: 2, alignItems: "center", flexWrap: "wrap" }}>
        <Typography variant="caption" color="text.secondary" sx={{ fontWeight: 500 }}>Show:</Typography>
        {(["all", "chains"] as const).map((f) => (
          <Chip
            key={f}
            label={f === "all" ? `All triples (${nodes.length} nodes)` : `Chain nodes only (${chainNodeCount} nodes)`}
            size="small"
            onClick={() => setFilter(f)}
            sx={{
              fontSize: 11,
              bgcolor: filter === f ? palette.grounded.light : "transparent",
              color: filter === f ? palette.grounded.main : "text.secondary",
              border: `1px solid ${filter === f ? palette.grounded.main + "60" : palette.border}`,
              cursor: "pointer",
            }}
          />
        ))}
        <Typography variant="caption" color="text.secondary" sx={{ ml: "auto", fontSize: 10 }}>
          Drag to rotate · Scroll to zoom · Click a connection to focus
        </Typography>
      </Box>

      {/* Main area: 3D canvas + side panel */}
      <Box sx={{ display: "flex", gap: 0, borderRadius: 2, overflow: "hidden", border: `1px solid ${panelBorder}` }}>

        {/* 3D canvas */}
        <Box ref={containerRef} sx={{ flex: 1, bgcolor: bg, position: "relative", minWidth: 0 }}>
          <div ref={mountRef} style={{ width: dims.w, height: dims.h }} />
        </Box>

        {/* Side panel */}
        <Box
          sx={{
            width: 260,
            flexShrink: 0,
            bgcolor: panelBg,
            borderLeft: `1px solid ${panelBorder}`,
            display: "flex",
            flexDirection: "column",
            height: dims.h,
            overflow: "hidden",
          }}
        >
          {/* Panel header */}
          <Box sx={{ px: 1.5, py: 1, borderBottom: `1px solid ${panelBorder}`, flexShrink: 0 }}>
            <Typography variant="caption" sx={{ fontWeight: 700, fontSize: 10.5, color: "text.secondary", letterSpacing: "0.06em", textTransform: "uppercase" }}>
              Connections
            </Typography>
            <Typography variant="caption" color="text.secondary" sx={{ display: "block", fontSize: 9.5, mt: 0.25 }}>
              {graphData.links.length} edges · click to focus
            </Typography>
          </Box>

          {/* Scrollable connection list */}
          <Box sx={{ flex: 1, overflowY: "auto", py: 0.5 }}>
            {(graphData.links as Link3D[]).map((link, i) => {
              const srcId = nodeId(link.source);
              const tgtId = nodeId(link.target);
              const key = `${srcId}|${tgtId}`;
              const isSelected = selectedLinkKey === key;
              const srcNode = nodes.find((n) => n.id === srcId);
              const tgtNode = nodes.find((n) => n.id === tgtId);
              const srcLabel = srcNode?.label ?? srcId;
              const tgtLabel = tgtNode?.label ?? tgtId;
              const srcColor = TAG_COLORS[srcNode?.semantic_type ?? "unknown"] ?? TAG_COLORS.unknown;
              const tgtColor = TAG_COLORS[tgtNode?.semantic_type ?? "unknown"] ?? TAG_COLORS.unknown;

              return (
                <Box
                  key={i}
                  onClick={() => handleLinkClick(srcId, tgtId)}
                  sx={{
                    px: 1.5,
                    py: 0.75,
                    cursor: "pointer",
                    borderLeft: isSelected ? `3px solid #f5a623` : "3px solid transparent",
                    bgcolor: isSelected
                      ? isDark ? "rgba(245,166,35,0.08)" : "rgba(245,166,35,0.06)"
                      : link.in_chain
                      ? isDark ? "rgba(255,255,255,0.03)" : "rgba(0,0,0,0.02)"
                      : "transparent",
                    "&:hover": {
                      bgcolor: isDark ? "rgba(255,255,255,0.05)" : "rgba(0,0,0,0.04)",
                    },
                    transition: "background-color 0.1s",
                  }}
                >
                  {/* Source node */}
                  <Box sx={{ display: "flex", alignItems: "center", gap: 0.5 }}>
                    <Box sx={{ width: 6, height: 6, borderRadius: "50%", bgcolor: srcColor, flexShrink: 0 }} />
                    <Typography
                      variant="caption"
                      sx={{ fontSize: 9.5, color: "text.primary", lineHeight: 1.3, wordBreak: "break-word" }}
                    >
                      {srcLabel.length > 22 ? srcLabel.slice(0, 21) + "…" : srcLabel}
                    </Typography>
                  </Box>

                  {/* Predicate */}
                  <Box sx={{ pl: 1.5, my: 0.25 }}>
                    <Typography
                      variant="caption"
                      sx={{
                        fontSize: 8.5,
                        fontFamily: "monospace",
                        color: link.in_chain
                          ? isDark ? "#aad4ff" : "#185fa5"
                          : "text.secondary",
                        fontWeight: link.in_chain ? 700 : 400,
                      }}
                    >
                      ↳ {link.predicate}
                    </Typography>
                  </Box>

                  {/* Target node */}
                  <Box sx={{ display: "flex", alignItems: "center", gap: 0.5 }}>
                    <Box sx={{ width: 6, height: 6, borderRadius: "50%", bgcolor: tgtColor, flexShrink: 0 }} />
                    <Typography
                      variant="caption"
                      sx={{ fontSize: 9.5, color: "text.primary", lineHeight: 1.3, wordBreak: "break-word" }}
                    >
                      {tgtLabel.length > 22 ? tgtLabel.slice(0, 21) + "…" : tgtLabel}
                    </Typography>
                  </Box>
                </Box>
              );
            })}
          </Box>

          {/* Selected link detail */}
          {selectedLinkKey && (() => {
            const [srcId, tgtId] = selectedLinkKey.split("|");
            const srcNode = nodes.find((n) => n.id === srcId);
            const tgtNode = nodes.find((n) => n.id === tgtId);
            const link = graphData.links.find((l) => nodeId(l.source) === srcId && nodeId(l.target) === tgtId) as Link3D | undefined;
            if (!link) return null;
            return (
              <Box sx={{ px: 1.5, py: 1, borderTop: `1px solid ${panelBorder}`, flexShrink: 0, bgcolor: isDark ? "rgba(245,166,35,0.06)" : "rgba(245,166,35,0.05)" }}>
                <Typography variant="caption" sx={{ fontWeight: 700, fontSize: 9.5, color: "#f5a623", display: "block", mb: 0.25 }}>
                  Selected
                </Typography>
                <Typography variant="caption" sx={{ fontSize: 9, color: "text.secondary", lineHeight: 1.4, display: "block" }}>
                  {srcNode?.label ?? srcId} [{srcNode?.semantic_type ?? "?"}]
                </Typography>
                <Typography variant="caption" sx={{ fontSize: 8.5, fontFamily: "monospace", color: "#f5a623", display: "block" }}>
                  — {link.predicate} →
                </Typography>
                <Typography variant="caption" sx={{ fontSize: 9, color: "text.secondary", lineHeight: 1.4, display: "block" }}>
                  {tgtNode?.label ?? tgtId} [{tgtNode?.semantic_type ?? "?"}]
                </Typography>
              </Box>
            );
          })()}
        </Box>
      </Box>

      {/* Legend */}
      <Box sx={{ mt: 2, display: "flex", gap: 2, flexWrap: "wrap" }}>
        {Object.entries(TAG_COLORS)
          .filter(([k]) => k !== "unknown")
          .map(([type, color]) => (
            <Box key={type} sx={{ display: "flex", alignItems: "center", gap: 0.75 }}>
              <Box sx={{ width: 9, height: 9, borderRadius: "50%", bgcolor: color }} />
              <Typography variant="caption" sx={{ color: "text.secondary", fontSize: 10 }}>{type}</Typography>
            </Box>
          ))}
        <Box sx={{ display: "flex", alignItems: "center", gap: 0.75 }}>
          <Box sx={{ width: 16, height: 2, bgcolor: isDark ? "#e0e0e0" : "#444" }} />
          <Typography variant="caption" sx={{ color: "text.secondary", fontSize: 10 }}>chain edge</Typography>
        </Box>
        <Box sx={{ display: "flex", alignItems: "center", gap: 0.75 }}>
          <Box sx={{ width: 16, height: 3, bgcolor: "#f5a623", borderRadius: 1 }} />
          <Typography variant="caption" sx={{ color: "text.secondary", fontSize: 10 }}>selected</Typography>
        </Box>
      </Box>
    </Box>
  );
}
