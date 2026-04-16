import { Box, Chip, Table, TableBody, TableCell, TableHead, TableRow, Typography } from "@mui/material";
import { Alignment, Segment } from "../types";

interface ReasoningTraceProps {
  segment: Segment;
}

const ReasoningTrace = ({ segment }: ReasoningTraceProps) => {
  const alignmentMap = new Map(segment.alignments.map((a) => [a.feature_id, a]));

  return (
    <Box display="flex" flexDirection="column" gap={2}>
      <Box>
        <Typography variant="subtitle2" color="text.secondary" gutterBottom>
          KG path
        </Typography>
        <Box display="flex" flexWrap="wrap" gap={1}>
          {segment.kg_path.length === 0 && (
            <Typography variant="body2" color="text.secondary">
              No short path recovered from aligned features.
            </Typography>
          )}
          {segment.kg_path.map((node, index) => (
            <Box key={`${node}-${index}`} display="flex" alignItems="center" gap={1}>
              <Chip label={node} size="small" sx={{ backgroundColor: "#FAEEDA" }} />
              {index < segment.kg_path.length - 1 && (
                <Typography color="text.secondary">→</Typography>
              )}
            </Box>
          ))}
        </Box>
      </Box>

      <Box>
        <Typography variant="subtitle2" color="text.secondary" gutterBottom>
          Feature alignments
        </Typography>
        <Table size="small">
          <TableHead>
            <TableRow>
              <TableCell>Feature</TableCell>
              <TableCell>KG Node</TableCell>
              <TableCell align="right">Similarity</TableCell>
            </TableRow>
          </TableHead>
          <TableBody>
            {segment.features.map((feature) => {
              const alignment = alignmentMap.get(feature.feature_id) as Alignment | undefined;
              return (
                <TableRow key={feature.feature_id}>
                  <TableCell>
                    <Typography variant="body2" fontFamily="JetBrains Mono, monospace">
                      {feature.feature_id}
                    </Typography>
                    <Typography variant="caption" color="text.secondary">
                      {feature.label}
                    </Typography>
                  </TableCell>
                  <TableCell>
                    {alignment?.aligned ? alignment.kg_node_id : "Unaligned"}
                  </TableCell>
                  <TableCell align="right">
                    {alignment ? alignment.similarity.toFixed(2) : "--"}
                  </TableCell>
                </TableRow>
              );
            })}
          </TableBody>
        </Table>
      </Box>
    </Box>
  );
};

export default ReasoningTrace;
