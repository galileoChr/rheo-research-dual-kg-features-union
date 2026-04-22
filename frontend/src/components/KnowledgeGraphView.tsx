import { Box, Typography } from "@mui/material";
import { useMemo, useState } from "react";
import { KGEdge, KGNode, Segment } from "../types";

interface KnowledgeGraphViewProps {
  nodes: KGNode[];
  edges: KGEdge[];
  segments: Segment[];
}

const KnowledgeGraphView = ({ nodes, edges, segments }: KnowledgeGraphViewProps) => {
  const features = segments.flatMap((segment) => segment.features);
  const alignments = segments.flatMap((segment) => segment.alignments).filter((a) => a.aligned && a.kg_node_id);

  const domainNodes = nodes.slice(0, 60);
  const featureNodes = features.slice(0, 30);

  const height = 360;
  const width = 860;
  const leftX = 140;
  const rightX = 720;
  const midX = 430;

  const domainY = (index: number) => 40 + (index * (height - 80)) / Math.max(domainNodes.length - 1, 1);
  const featureY = (index: number) => 40 + (index * (height - 80)) / Math.max(featureNodes.length - 1, 1);

  const domainIndex = new Map(domainNodes.map((node, index) => [node.id, index]));
  const featureIndex = new Map(featureNodes.map((node, index) => [node.feature_id, index]));

  const [hovered, setHovered] = useState<{ type: "kg" | "feature"; id: string } | null>(null);
  const [selected, setSelected] = useState<{ type: "kg" | "feature"; id: string } | null>(null);

  const active = hovered ?? selected;

  const activeLinks = useMemo(() => {
    if (!active) return new Set<string>();
    const ids = new Set<string>();
    for (const a of alignments) {
      if (
        (active.type === "kg" && a.kg_node_id === active.id) ||
        (active.type === "feature" && a.feature_id === active.id)
      ) {
        ids.add(`${a.feature_id}-${a.kg_node_id}`);
      }
    }
    return ids;
  }, [active, alignments]);

  const activeNode = useMemo(() => {
    if (!active) return null;
    if (active.type === "kg") {
      return nodes.find((n) => n.id === active.id);
    }
    return features.find((f) => f.feature_id === active.id);
  }, [active, nodes, features]);

  const links = alignments
    .map((alignment) => {
      const dIdx = domainIndex.get(alignment.kg_node_id || "");
      const fIdx = featureIndex.get(alignment.feature_id);
      if (dIdx === undefined || fIdx === undefined) return null;
      return {
        id: `${alignment.feature_id}-${alignment.kg_node_id}`,
        x1: leftX + 12,
        y1: domainY(dIdx),
        x2: rightX - 12,
        y2: featureY(fIdx),
      };
    })
    .filter(Boolean) as Array<{ id: string; x1: number; y1: number; x2: number; y2: number }>;

  const domainEdges = edges
    .map((edge) => {
      const sIdx = domainIndex.get(edge.source);
      const tIdx = domainIndex.get(edge.target);
      if (sIdx === undefined || tIdx === undefined) return null;
      return {
        id: `${edge.source}-${edge.target}-${edge.relation}`,
        x1: leftX,
        y1: domainY(sIdx),
        x2: leftX,
        y2: domainY(tIdx),
        relation: edge.relation,
      };
    })
    .filter(Boolean) as Array<{ id: string; x1: number; y1: number; x2: number; y2: number; relation: string }>;

  return (
    <Box>
      <Typography variant="subtitle2" color="text.secondary" gutterBottom>
        Knowledge graph alignment
      </Typography>
      <Box
        sx={{
          border: "1px solid rgba(0,0,0,0.08)",
          borderRadius: 2,
          backgroundColor: "#FFFFFF",
          overflow: "hidden",
        }}
      >
        <svg width="100%" height={height} viewBox={`0 0 ${width} ${height}`}>
          {domainEdges.map((edge) => (
            <line
              key={edge.id}
              x1={edge.x1}
              y1={edge.y1}
              x2={edge.x2}
              y2={edge.y2}
              stroke="#0F6E56"
              strokeOpacity={0.2}
              strokeWidth={1}
            />
          ))}

          {links.map((link) => (
            <line
              key={link.id}
              x1={link.x1}
              y1={link.y1}
              x2={link.x2}
              y2={link.y2}
              stroke="#854F0B"
              strokeOpacity={activeLinks.size === 0 || activeLinks.has(link.id) ? 0.6 : 0.15}
              strokeWidth={activeLinks.has(link.id) ? 2 : 1}
            />
          ))}

          {domainNodes.map((node, index) => (
            <g
              key={node.id}
              transform={`translate(${leftX}, ${domainY(index)})`}
              onMouseEnter={() => setHovered({ type: "kg", id: node.id })}
              onMouseLeave={() => setHovered(null)}
              onClick={() => setSelected({ type: "kg", id: node.id })}
              style={{ cursor: "pointer" }}
            >
              <circle r={active?.type === "kg" && active.id === node.id ? 9 : 7} fill="#0F6E56" />
              <text x={14} y={4} fontSize={11} fill="#2C2C2A">
                {node.label}
              </text>
            </g>
          ))}

          {featureNodes.map((node, index) => (
            <g
              key={node.feature_id}
              transform={`translate(${rightX}, ${featureY(index)})`}
              onMouseEnter={() => setHovered({ type: "feature", id: node.feature_id })}
              onMouseLeave={() => setHovered(null)}
              onClick={() => setSelected({ type: "feature", id: node.feature_id })}
              style={{ cursor: "pointer" }}
            >
              <circle r={active?.type === "feature" && active.id === node.feature_id ? 9 : 7} fill="#185FA5" />
              <text x={-12} y={4} fontSize={11} fill="#2C2C2A" textAnchor="end">
                {node.label.slice(0, 28)}
              </text>
            </g>
          ))}

          <g transform={`translate(${midX}, 24)`}>
            <rect x={-70} y={0} width={140} height={26} rx={10} fill="#FAEEDA" />
            <text x={0} y={17} textAnchor="middle" fontSize={11} fill="#2C2C2A">
              Translation / Alignment
            </text>
          </g>
        </svg>
      </Box>
      {activeNode && (
        <Box sx={{ mt: 1.5, p: 1.5, border: "1px solid rgba(0,0,0,0.08)", borderRadius: 2 }}>
          {"feature_id" in activeNode ? (
            <>
              <Typography variant="subtitle2">Feature</Typography>
              <Typography variant="body2">{activeNode.label}</Typography>
              <Typography variant="caption" sx={{ fontFamily: "JetBrains Mono, monospace" }}>
                {activeNode.feature_id}
              </Typography>
            </>
          ) : (
            <>
              <Typography variant="subtitle2">KG Node</Typography>
              <Typography variant="body2">{activeNode.label}</Typography>
              <Typography variant="caption" sx={{ fontFamily: "JetBrains Mono, monospace" }}>
                {activeNode.ontology_code ?? activeNode.id}
              </Typography>
            </>
          )}
        </Box>
      )}
    </Box>
  );
};

export default KnowledgeGraphView;
