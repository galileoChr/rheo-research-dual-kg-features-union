import { Box, Chip, Typography, useMediaQuery, useTheme } from "@mui/material";
import { useEffect, useMemo, useRef, useState } from "react";
import type { LogicChain, LogicEdge, LogicFrame, LogicGraph } from "../types";
import { useRheoTheme } from "../hooks/useRheoTheme";

const ROLE_COLORS: Record<string, string> = {
  background: "#4e79a7",
  evidence: "#59a14f",
  method: "#9c755f",
  result: "#f28e2b",
  recommendation: "#2ca58d",
  gap: "#e15759",
  definition: "#7b61ff",
  statement: "#8c8c8c",
};

const EDGE_COLORS: Record<string, string> = {
  role_supports: "#2ca58d",
  role_reveals: "#e15759",
  role_produces: "#f28e2b",
  role_indicates: "#d95f02",
  role_motivates: "#7b61ff",
  role_sets_context_for: "#4e79a7",
  role_defines_input_for: "#9c755f",
  role_contrasted_by: "#b07aa1",
  shared_anchor: "#185fa5",
  lexical_attention: "#8c8c8c",
  text_adjacency: "#bab0ac",
};

interface LogicNode3D extends LogicFrame {
  id: string;
  label: string;
  in_chain: boolean;
  x?: number;
  y?: number;
  z?: number;
}

interface LogicLink3D extends Omit<LogicEdge, "source" | "target"> {
  source: string | LogicNode3D;
  target: string | LogicNode3D;
  in_chain: boolean;
}

interface DocumentLogic3DProps {
  graph: LogicGraph;
  chains: LogicChain[];
}

function nodeId(node: string | LogicNode3D): string {
  return typeof node === "string" ? node : node.id;
}

function frameId(frame: Pick<LogicFrame, "frame_id" | "id">): string {
  return frame.frame_id ?? frame.id ?? "";
}

function truncate(text: string, max = 88): string {
  return text.length > max ? `${text.slice(0, max - 1)}...` : text;
}

function humanize(value: string): string {
  return value.replace(/_/g, " ");
}

function rgba(hex: string, alpha: number): string {
  const r = parseInt(hex.slice(1, 3), 16);
  const g = parseInt(hex.slice(3, 5), 16);
  const b = parseInt(hex.slice(5, 7), 16);
  return `rgba(${r},${g},${b},${alpha})`;
}

export function DocumentLogic3D({ graph, chains }: DocumentLogic3DProps) {
  const palette = useRheoTheme();
  const theme = useTheme();
  const isMobile = useMediaQuery(theme.breakpoints.down("sm"));
  const isDark = theme.palette.mode === "dark";

  const mountRef = useRef<HTMLDivElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const graphRef = useRef<any>(null);
  const isDarkRef = useRef(isDark);
  const selectedLinkRef = useRef<string | null>(null);
  const selectedNodeRef = useRef<string | null>(null);

  const [filter, setFilter] = useState<"all" | "chains">("all");
  const [dims, setDims] = useState({ w: 800, h: 520 });
  const [selectedLinkKey, setSelectedLinkKey] = useState<string | null>(null);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);

  useEffect(() => {
    isDarkRef.current = isDark;
    if (graphRef.current) {
      graphRef.current.backgroundColor(isDark ? "#111318" : "#f0f4f8");
      graphRef.current.refresh();
    }
  }, [isDark]);

  const chainFrameIds = useMemo(() => {
    const ids = new Set<string>();
    for (const chain of chains) {
      for (const frame of chain.frames) {
        const id = frameId(frame);
        if (id) ids.add(id);
      }
    }
    return ids;
  }, [chains]);

  const chainLinkKeys = useMemo(() => {
    const keys = new Set<string>();
    for (const chain of chains) for (const edge of chain.edges) keys.add(`${edge.source}|${edge.target}|${edge.type}`);
    return keys;
  }, [chains]);

  const nodes = useMemo<LogicNode3D[]>(
    () =>
      graph.nodes.map((frame) => {
        const id = frameId(frame);
        return {
          ...frame,
          frame_id: frame.frame_id ?? id,
          id,
          label: `${frame.role}: ${truncate(frame.text, 70)}`,
          in_chain: chainFrameIds.has(id),
        };
      }),
    [graph.nodes, chainFrameIds]
  );

  const links = useMemo<LogicLink3D[]>(
    () =>
      graph.edges.map((edge) => ({
        ...edge,
        in_chain: chainLinkKeys.has(`${edge.source}|${edge.target}|${edge.type}`),
      })),
    [graph.edges, chainLinkKeys]
  );

  const graphData = useMemo(() => {
    if (filter === "chains") {
      return { nodes: nodes.filter((node) => node.in_chain), links: links.filter((link) => link.in_chain) };
    }
    return { nodes, links };
  }, [filter, nodes, links]);

  const selectedNeighborhood = useMemo(() => {
    if (!selectedNodeId) return { neighborIds: new Set<string>(), linkKeys: new Set<string>() };
    const neighborIds = new Set<string>([selectedNodeId]);
    const linkKeys = new Set<string>();
    for (const link of graphData.links as LogicLink3D[]) {
      const sourceId = nodeId(link.source);
      const targetId = nodeId(link.target);
      if (sourceId === selectedNodeId || targetId === selectedNodeId) {
        neighborIds.add(sourceId);
        neighborIds.add(targetId);
        linkKeys.add(`${sourceId}|${targetId}|${link.type}`);
      }
    }
    return { neighborIds, linkKeys };
  }, [graphData.links, selectedNodeId]);

  useEffect(() => {
    selectedNodeRef.current = selectedNodeId;
    graphRef.current?.refresh();
  }, [selectedNodeId]);

  useEffect(() => {
    if (!mountRef.current) return;
    let cancelled = false;

    import("3d-force-graph").then(({ default: ForceGraph3D }) => {
      if (cancelled || !mountRef.current) return;

      const forceGraph = (ForceGraph3D as any)()(mountRef.current)
        .backgroundColor(isDarkRef.current ? "#111318" : "#f0f4f8")
        .nodeId("id")
        .nodeLabel((node: LogicNode3D) => `${node.role}\n${node.text}`)
        .nodeColor((node: LogicNode3D) => {
          const color = ROLE_COLORS[node.role] ?? ROLE_COLORS.statement;
          if (node.id === selectedNodeRef.current) return color;
          if (selectedNodeRef.current) {
            const selected = selectedNodeRef.current;
            const isNeighbor = (graphRef.current?.graphData().links ?? []).some((link: LogicLink3D) => {
              const sourceId = nodeId(link.source);
              const targetId = nodeId(link.target);
              return (sourceId === selected && targetId === node.id) || (targetId === selected && sourceId === node.id);
            });
            return rgba(color, isNeighbor ? 0.76 : isDarkRef.current ? 0.12 : 0.18);
          }
          return node.in_chain ? color : rgba(color, isDarkRef.current ? 0.38 : 0.52);
        })
        .nodeVal((node: LogicNode3D) => {
          if (node.id === selectedNodeRef.current) return 9;
          return node.in_chain ? 6 : 3;
        })
        .linkColor((link: LogicLink3D) => {
          const key = `${nodeId(link.source)}|${nodeId(link.target)}|${link.type}`;
          if (key === selectedLinkRef.current) return "#f5a623";
          const color = EDGE_COLORS[link.type] ?? "#999999";
          if (selectedNodeRef.current) {
            const touchesSelected = nodeId(link.source) === selectedNodeRef.current || nodeId(link.target) === selectedNodeRef.current;
            return touchesSelected ? color : isDarkRef.current ? rgba(color, 0.07) : rgba(color, 0.05);
          }
          if (link.in_chain) return color;
          return isDarkRef.current ? rgba(color, 0.2) : rgba(color, 0.16);
        })
        .linkWidth((link: LogicLink3D) => {
          const key = `${nodeId(link.source)}|${nodeId(link.target)}|${link.type}`;
          if (key === selectedLinkRef.current) return 4;
          if (selectedNodeRef.current) {
            const touchesSelected = nodeId(link.source) === selectedNodeRef.current || nodeId(link.target) === selectedNodeRef.current;
            return touchesSelected ? Math.max(1.8, link.weight * 3.2) : 0.25;
          }
          return link.in_chain ? Math.max(1.5, link.weight * 3) : Math.max(0.35, link.weight);
        })
        .linkLabel((link: LogicLink3D) => `${humanize(link.type)}: ${link.reason}`)
        .linkDirectionalArrowLength(4)
        .linkDirectionalArrowRelPos(1)
        .linkDirectionalParticles((link: LogicLink3D) => {
          if (selectedNodeRef.current && (nodeId(link.source) === selectedNodeRef.current || nodeId(link.target) === selectedNodeRef.current)) {
            return 2;
          }
          return link.in_chain ? 3 : 0;
        })
        .linkDirectionalParticleSpeed(0.006)
        .onNodeClick((node: LogicNode3D) => {
          const next = selectedNodeRef.current === node.id ? null : node.id;
          selectedLinkRef.current = null;
          selectedNodeRef.current = next;
          setSelectedLinkKey(null);
          setSelectedNodeId(next);
          forceGraph.refresh();
          if (next && node.x !== undefined && node.y !== undefined && node.z !== undefined) {
            forceGraph.cameraPosition(
              { x: node.x + 150, y: node.y + 70, z: node.z + 210 },
              { x: node.x, y: node.y, z: node.z },
              800
            );
          }
        })
        .cooldownTicks(120)
        .d3AlphaDecay(0.025)
        .d3VelocityDecay(0.32)
        .graphData(graphData);

      graphRef.current = forceGraph;
    });

    return () => {
      cancelled = true;
      if (graphRef.current?._destructor) graphRef.current._destructor();
      graphRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    graphRef.current?.graphData(graphData);
  }, [graphData]);

  useEffect(() => {
    if (!containerRef.current) return;
    const observer = new ResizeObserver((entries) => {
      const { width } = entries[0].contentRect;
      const h = isMobile ? Math.min(420, Math.max(300, width * 0.86)) : Math.min(560, Math.max(380, width * 0.58));
      setDims({ w: width, h });
      graphRef.current?.width(width).height(h);
    });
    observer.observe(containerRef.current);
    return () => observer.disconnect();
  }, [isMobile]);

  useEffect(() => {
    graphRef.current?.width(dims.w).height(dims.h);
  }, [dims]);

  function focusLink(sourceId: string, targetId: string) {
    if (!graphRef.current) return;
    const { nodes: simNodes } = graphRef.current.graphData();
    const source = simNodes.find((node: any) => node.id === sourceId);
    const target = simNodes.find((node: any) => node.id === targetId);
    if (!source || !target || source.x === undefined) return;
    const mx = (source.x + target.x) / 2;
    const my = (source.y + target.y) / 2;
    const mz = (source.z + target.z) / 2;
    graphRef.current.cameraPosition({ x: mx + 190, y: my + 80, z: mz + 230 }, { x: mx, y: my, z: mz }, 800);
  }

  function handleLinkClick(sourceId: string, targetId: string, type: string) {
    const key = `${sourceId}|${targetId}|${type}`;
    const next = selectedLinkRef.current === key ? null : key;
    selectedLinkRef.current = next;
    selectedNodeRef.current = null;
    setSelectedLinkKey(next);
    setSelectedNodeId(null);
    graphRef.current?.refresh();
    if (next) focusLink(sourceId, targetId);
  }

  const nodeMap = useMemo(() => new Map(nodes.map((node) => [node.id, node])), [nodes]);
  const visibleLinks = useMemo(() => {
    const raw = graphData.links as LogicLink3D[];
    return [...raw].sort((left, right) => {
      const leftKey = `${nodeId(left.source)}|${nodeId(left.target)}|${left.type}`;
      const rightKey = `${nodeId(right.source)}|${nodeId(right.target)}|${right.type}`;
      const leftSelected = leftKey === selectedLinkKey ? 1 : 0;
      const rightSelected = rightKey === selectedLinkKey ? 1 : 0;
      if (leftSelected !== rightSelected) return rightSelected - leftSelected;
      const leftRelated = selectedNeighborhood.linkKeys.has(leftKey) ? 1 : 0;
      const rightRelated = selectedNeighborhood.linkKeys.has(rightKey) ? 1 : 0;
      if (leftRelated !== rightRelated) return rightRelated - leftRelated;
      if (left.in_chain !== right.in_chain) return left.in_chain ? -1 : 1;
      return right.weight - left.weight;
    });
  }, [graphData.links, selectedLinkKey, selectedNeighborhood.linkKeys]);
  const chainNodeCount = nodes.filter((node) => node.in_chain).length;
  const selectedNode = selectedNodeId ? nodeMap.get(selectedNodeId) : null;
  const selectedLink = selectedLinkKey
    ? visibleLinks.find((link) => `${nodeId(link.source)}|${nodeId(link.target)}|${link.type}` === selectedLinkKey)
    : null;

  const bg = isDark ? "#111318" : "#f0f4f8";
  const panelBg = isDark ? "#16191f" : "#f8fafc";
  const panelBorder = isDark ? "rgba(255,255,255,0.08)" : "rgba(0,0,0,0.08)";

  return (
    <Box>
      <Box sx={{ display: "flex", alignItems: "center", gap: 1, flexWrap: "wrap", mb: 1.5 }}>
        <Typography variant="caption" color="text.secondary" sx={{ fontWeight: 700 }}>
          3D sentence graph:
        </Typography>
        {(["all", "chains"] as const).map((value) => (
          <Chip
            key={value}
            label={value === "all" ? `All frames (${nodes.length})` : `Chain frames (${chainNodeCount})`}
            size="small"
            onClick={() => setFilter(value)}
            sx={{
              height: 24,
              fontSize: 10,
              cursor: "pointer",
              bgcolor: filter === value ? palette.features.light : "transparent",
              color: filter === value ? palette.features.main : "text.secondary",
              border: `1px solid ${filter === value ? `${palette.features.main}66` : palette.border}`,
            }}
          />
        ))}
        <Typography
          variant="caption"
          color="text.secondary"
          sx={{ ml: { xs: 0, sm: "auto" }, width: { xs: "100%", sm: "auto" }, fontSize: 10 }}
        >
          Drag to rotate · scroll to zoom · click frames or bridges to inspect
        </Typography>
      </Box>

      <Box
        sx={{
          display: "flex",
          flexDirection: { xs: "column", md: "row" },
          border: `1px solid ${panelBorder}`,
          overflow: "hidden",
        }}
      >
        <Box ref={containerRef} sx={{ flex: 1, minWidth: 0, width: "100%", bgcolor: bg }}>
          <div ref={mountRef} style={{ width: dims.w, height: dims.h }} />
        </Box>

        <Box
          sx={{
            width: { xs: "100%", md: 300 },
            flexShrink: 0,
            bgcolor: panelBg,
            borderLeft: { xs: 0, md: `1px solid ${panelBorder}` },
            borderTop: { xs: `1px solid ${panelBorder}`, md: 0 },
            display: "flex",
            flexDirection: "column",
            height: { xs: 300, md: dims.h },
            overflow: "hidden",
          }}
        >
          <Box sx={{ px: 1.5, py: 1, borderBottom: `1px solid ${panelBorder}` }}>
            <Typography variant="caption" sx={{ fontWeight: 800, fontSize: 10, color: "text.secondary", textTransform: "uppercase" }}>
              Bridges
            </Typography>
            <Typography variant="caption" color="text.secondary" sx={{ display: "block", fontSize: 9.5 }}>
              {selectedNode ? `${selectedNeighborhood.linkKeys.size} bridges touching selected frame` : `${visibleLinks.length} visible edges`}
            </Typography>
          </Box>

          <Box sx={{ flex: 1, overflowY: "auto", py: 0.5 }}>
            {visibleLinks.slice(0, isMobile ? 120 : 450).map((link, index) => {
              const sourceId = nodeId(link.source);
              const targetId = nodeId(link.target);
              const key = `${sourceId}|${targetId}|${link.type}`;
              const selected = selectedLinkKey === key;
              const related = selectedNeighborhood.linkKeys.has(key);
              const source = nodeMap.get(sourceId);
              const target = nodeMap.get(targetId);
              const color = EDGE_COLORS[link.type] ?? "#999999";
              return (
                <Box
                  key={`${key}-${index}`}
                  onClick={() => handleLinkClick(sourceId, targetId, link.type)}
                  sx={{
                    px: 1.5,
                    py: 0.85,
                    cursor: "pointer",
                    borderLeft: selected ? "3px solid #f5a623" : "3px solid transparent",
                    bgcolor: selected
                      ? isDark ? "rgba(245,166,35,0.08)" : "rgba(245,166,35,0.06)"
                      : related
                        ? isDark ? "rgba(88,166,255,0.09)" : "rgba(24,95,165,0.07)"
                      : link.in_chain
                        ? isDark ? "rgba(255,255,255,0.035)" : "rgba(0,0,0,0.025)"
                        : "transparent",
                    "&:hover": { bgcolor: isDark ? "rgba(255,255,255,0.05)" : "rgba(0,0,0,0.04)" },
                  }}
                >
                  <Typography variant="caption" sx={{ display: "block", fontSize: 9.5, fontWeight: 800, color }}>
                    {humanize(link.type)} · {link.weight.toFixed(2)}
                  </Typography>
                  <Typography variant="caption" color="text.secondary" sx={{ display: "block", fontSize: 9.5 }}>
                    {source?.role ?? "?"} {"->"} {target?.role ?? "?"} · {link.reason}
                  </Typography>
                  <Typography variant="caption" sx={{ display: "block", fontSize: 9, color: "text.primary", lineHeight: 1.35, mt: 0.25 }}>
                    {truncate(source?.text ?? sourceId, 78)}
                  </Typography>
                </Box>
              );
            })}
          </Box>

          {selectedNode && !selectedLink && (
            <Box sx={{ px: 1.5, py: 1.2, borderTop: `1px solid ${panelBorder}`, bgcolor: isDark ? "rgba(88,166,255,0.07)" : "rgba(24,95,165,0.06)" }}>
              <Typography variant="caption" sx={{ display: "block", fontWeight: 800, color: palette.features.main, fontSize: 10 }}>
                Selected frame
              </Typography>
              <Typography variant="caption" sx={{ display: "block", fontSize: 9.5, fontWeight: 700 }}>
                {selectedNode.role} · {selectedNode.section}
              </Typography>
              <Typography variant="caption" color="text.secondary" sx={{ display: "block", fontSize: 9, lineHeight: 1.4, mt: 0.5 }}>
                {selectedNode.text}
              </Typography>
            </Box>
          )}

          {selectedLink && (
            <Box sx={{ px: 1.5, py: 1.2, borderTop: `1px solid ${panelBorder}`, bgcolor: isDark ? "rgba(245,166,35,0.06)" : "rgba(245,166,35,0.05)" }}>
              <Typography variant="caption" sx={{ display: "block", fontWeight: 800, color: "#f5a623", fontSize: 10 }}>
                Selected bridge
              </Typography>
              <Typography variant="caption" sx={{ display: "block", fontSize: 9.5, fontWeight: 700 }}>
                {humanize(selectedLink.type)} via {selectedLink.reason}
              </Typography>
              <Typography variant="caption" color="text.secondary" sx={{ display: "block", fontSize: 9, lineHeight: 1.4, mt: 0.5 }}>
                {nodeMap.get(nodeId(selectedLink.source))?.text}
              </Typography>
              <Typography variant="caption" sx={{ display: "block", color: "#f5a623", fontSize: 9, my: 0.35 }}>
                {"->"} weight {selectedLink.weight.toFixed(2)} {"->"}
              </Typography>
              <Typography variant="caption" color="text.secondary" sx={{ display: "block", fontSize: 9, lineHeight: 1.4 }}>
                {nodeMap.get(nodeId(selectedLink.target))?.text}
              </Typography>
            </Box>
          )}
        </Box>
      </Box>

      <Box sx={{ mt: 1.5, display: "flex", gap: 1.5, flexWrap: "wrap" }}>
        {Object.entries(ROLE_COLORS).map(([role, color]) => (
          <Box key={role} sx={{ display: "flex", alignItems: "center", gap: 0.6 }}>
            <Box sx={{ width: 8, height: 8, borderRadius: "50%", bgcolor: color }} />
            <Typography variant="caption" color="text.secondary" sx={{ fontSize: 10 }}>
              {role}
            </Typography>
          </Box>
        ))}
      </Box>
    </Box>
  );
}
