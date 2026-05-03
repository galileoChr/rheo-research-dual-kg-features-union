import { Box, Chip, Typography } from "@mui/material";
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
  source: string;
  target: string;
  predicate: string;
  in_chain: boolean;
}

interface KnowledgeGraph3DProps {
  triples: LinkedTriple[];
  chains: ReasoningChain[];
}

function hexWithAlpha(hex: string, alpha: number): string {
  const r = parseInt(hex.slice(1, 3), 16);
  const g = parseInt(hex.slice(3, 5), 16);
  const b = parseInt(hex.slice(5, 7), 16);
  return `rgba(${r},${g},${b},${alpha})`;
}

export function KnowledgeGraph3D({ triples, chains }: KnowledgeGraph3DProps) {
  const palette = useRheoTheme();
  const mountRef = useRef<HTMLDivElement>(null);
  const graphRef = useRef<any>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const [filter, setFilter] = useState<"all" | "chains">("all");
  const [dims, setDims] = useState({ w: 800, h: 560 });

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
      links.push({
        source: srcId,
        target: tgtId,
        predicate: t.predicate,
        in_chain: chainLinkKeys.has(`${srcId}|${tgtId}`),
      });
    }

    return { nodes: Array.from(nodeMap.values()), links };
  }, [triples, chainNodeIds, chainLinkKeys]);

  const graphData = useMemo(() => {
    if (filter === "chains") {
      return {
        nodes: nodes.filter((n) => n.in_chain),
        links: links.filter((l) => l.in_chain),
      };
    }
    return { nodes, links };
  }, [nodes, links, filter]);

  // Mount the graph once
  useEffect(() => {
    if (!mountRef.current) return;

    let cancelled = false;

    import("3d-force-graph").then(({ default: ForceGraph3D }) => {
      if (cancelled || !mountRef.current) return;

      const graph = (ForceGraph3D as any)()(mountRef.current)
        .backgroundColor("#0d0d10")
        .nodeId("id")
        .nodeLabel((n: Node3D) => `${n.label} [${n.semantic_type}]`)
        .nodeColor((n: Node3D) => {
          const base = TAG_COLORS[n.semantic_type] ?? TAG_COLORS.unknown;
          return n.in_chain ? base : hexWithAlpha(base, 0.4);
        })
        .nodeVal((n: Node3D) => (n.in_chain ? 6 : 3))
        .linkColor((l: Link3D) => (l.in_chain ? "#ffffff" : "#ffffff22"))
        .linkWidth((l: Link3D) => (l.in_chain ? 2 : 0.5))
        .linkLabel((l: Link3D) => l.predicate)
        .linkDirectionalArrowLength(4)
        .linkDirectionalArrowRelPos(1)
        .linkDirectionalParticles((l: Link3D) => (l.in_chain ? 3 : 0))
        .linkDirectionalParticleSpeed(0.005)
        .linkDirectionalParticleColor(() => "#ffffff")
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

  // Update graph data when filter changes (after mount)
  useEffect(() => {
    if (!graphRef.current) return;
    graphRef.current.graphData(graphData);
  }, [graphData]);

  // Sync canvas size
  useEffect(() => {
    if (!containerRef.current) return;
    const obs = new ResizeObserver((entries) => {
      const { width } = entries[0].contentRect;
      const h = Math.min(560, Math.max(360, width * 0.6));
      setDims({ w: width, h });
      if (graphRef.current) {
        graphRef.current.width(width).height(h);
      }
    });
    obs.observe(containerRef.current);
    return () => obs.disconnect();
  }, []);

  // Sync dims to canvas on mount
  useEffect(() => {
    if (graphRef.current) {
      graphRef.current.width(dims.w).height(dims.h);
    }
  }, [dims]);

  const chainNodeCount = nodes.filter((n) => n.in_chain).length;

  return (
    <Box>
      {/* Controls */}
      <Box sx={{ display: "flex", gap: 1.5, mb: 2, alignItems: "center", flexWrap: "wrap" }}>
        <Typography variant="caption" color="text.secondary" sx={{ fontWeight: 500 }}>
          Show:
        </Typography>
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
          Drag to rotate · Scroll to zoom · Click node to focus
        </Typography>
      </Box>

      {/* 3D canvas */}
      <Box
        ref={containerRef}
        sx={{
          borderRadius: 2,
          overflow: "hidden",
          border: `1px solid ${palette.border}`,
          bgcolor: "#0d0d10",
          position: "relative",
          width: "100%",
        }}
      >
        <div ref={mountRef} style={{ width: dims.w, height: dims.h }} />
      </Box>

      {/* Legend */}
      <Box sx={{ mt: 2, display: "flex", gap: 2, flexWrap: "wrap" }}>
        {Object.entries(TAG_COLORS)
          .filter(([k]) => k !== "unknown")
          .map(([type, color]) => (
            <Box key={type} sx={{ display: "flex", alignItems: "center", gap: 0.75 }}>
              <Box sx={{ width: 9, height: 9, borderRadius: "50%", bgcolor: color }} />
              <Typography variant="caption" sx={{ color: "#999", fontSize: 10 }}>
                {type}
              </Typography>
            </Box>
          ))}
        <Box sx={{ display: "flex", alignItems: "center", gap: 0.75 }}>
          <Box sx={{ width: 20, height: 2, bgcolor: "#ffffff" }} />
          <Typography variant="caption" sx={{ color: "#999", fontSize: 10 }}>
            chain edge (animated)
          </Typography>
        </Box>
      </Box>
    </Box>
  );
}
