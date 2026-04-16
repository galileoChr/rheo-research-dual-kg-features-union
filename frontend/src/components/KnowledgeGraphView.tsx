import { Box, Typography } from "@mui/material";
import { Alignment, KGNode, Segment } from "../types";

interface KnowledgeGraphViewProps {
  nodes: KGNode[];
  segments: Segment[];
}

const KnowledgeGraphView = ({ nodes, segments }: KnowledgeGraphViewProps) => {
  const features = segments.flatMap((segment) => segment.features);
  const alignments = segments.flatMap((segment) => segment.alignments).filter((a) => a.aligned && a.kg_node_id);

  const domainNodes = nodes.slice(0, 30);
  const featureNodes = features.slice(0, 20);

  const height = 360;
  const width = 860;
  const leftX = 140;
  const rightX = 720;
  const midX = 430;

  const domainY = (index: number) => 40 + (index * (height - 80)) / Math.max(domainNodes.length - 1, 1);
  const featureY = (index: number) => 40 + (index * (height - 80)) / Math.max(featureNodes.length - 1, 1);

  const domainIndex = new Map(domainNodes.map((node, index) => [node.id, index]));
  const featureIndex = new Map(featureNodes.map((node, index) => [node.feature_id, index]));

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
          {links.map((link) => (
            <line
              key={link.id}
              x1={link.x1}
              y1={link.y1}
              x2={link.x2}
              y2={link.y2}
              stroke="#854F0B"
              strokeOpacity={0.35}
              strokeWidth={1}
            />
          ))}

          {domainNodes.map((node, index) => (
            <g key={node.id} transform={`translate(${leftX}, ${domainY(index)})`}>
              <circle r={7} fill="#0F6E56" />
              <text x={14} y={4} fontSize={11} fill="#2C2C2A">
                {node.label}
              </text>
            </g>
          ))}

          {featureNodes.map((node, index) => (
            <g key={node.feature_id} transform={`translate(${rightX}, ${featureY(index)})`}>
              <circle r={7} fill="#185FA5" />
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
    </Box>
  );
};

export default KnowledgeGraphView;
