import { Box, Typography } from "@mui/material";

const ArchitectureGraph = () => {
  return (
    <Box>
      <Typography variant="subtitle2" color="text.secondary" gutterBottom>
        Architecture flow
      </Typography>
      <svg width="100%" height="140" viewBox="0 0 700 140">
        <defs>
          <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 0 L 10 5 L 0 10 z" fill="#5F5E5A" />
          </marker>
        </defs>
        {[
          { x: 40, label: "Prompt" },
          { x: 180, label: "Features" },
          { x: 320, label: "Align" },
          { x: 460, label: "Grounding" },
          { x: 600, label: "Segments" },
        ].map((node, index) => (
          <g key={node.label}>
            <rect x={node.x} y={40} width={90} height={50} rx={10} fill="#FFFFFF" stroke="#5F5E5A" />
            <text x={node.x + 45} y={70} textAnchor="middle" fontSize="12" fill="#2C2C2A">
              {node.label}
            </text>
            {index < 4 && (
              <line
                x1={node.x + 90}
                y1={65}
                x2={node.x + 140}
                y2={65}
                stroke="#5F5E5A"
                strokeWidth="1.5"
                markerEnd="url(#arrow)"
              />
            )}
          </g>
        ))}
      </svg>
    </Box>
  );
};

export default ArchitectureGraph;
