import {
  Box,
  Chip,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableRow,
  Typography
} from "@mui/material";
import type { Alignment, SAEFeature } from "../types";
import { palette } from "../theme";

type Props = {
  alignments: Alignment[];
  features: SAEFeature[];
  kgPath: string[];
};

export function ReasoningTrace({ alignments, features, kgPath }: Props) {
  return (
    <Box sx={{ mt: 2 }}>
      <Typography variant="subtitle2">KG Path</Typography>
      <Box sx={{ display: "flex", gap: 1, flexWrap: "wrap", mt: 1 }}>
        {kgPath.length === 0 && (
          <Typography variant="body2" color="text.secondary">
            No reconstructed path yet.
          </Typography>
        )}
        {kgPath.map((node, idx) => (
          <Chip key={`${node}-${idx}`} label={node} size="small" />
        ))}
      </Box>

      <Typography variant="subtitle2" sx={{ mt: 2 }}>
        Feature Alignments
      </Typography>
      <Table size="small">
        <TableHead>
          <TableRow>
            <TableCell>Feature</TableCell>
            <TableCell>Similarity</TableCell>
            <TableCell>KG Node</TableCell>
            <TableCell>Status</TableCell>
          </TableRow>
        </TableHead>
        <TableBody>
          {alignments.map((a) => {
            const feat = features.find((f) => f.feature_id === a.feature_id);
            return (
              <TableRow key={a.feature_id}>
                <TableCell>
                  <Typography variant="body2">
                    {feat?.label ?? a.feature_id}
                  </Typography>
                  <Box sx={{ display: "flex", alignItems: "center", gap: 1, mt: 0.5 }}>
                    <Typography
                      variant="caption"
                      sx={{ fontFamily: "JetBrains Mono, monospace", color: "text.secondary" }}
                    >
                      {a.feature_id}
                    </Typography>
                    {feat?.label_source && (
                      <Typography
                        variant="caption"
                        sx={{
                          px: 0.8,
                          py: 0.2,
                          borderRadius: 1,
                          border: "1px solid rgba(0,0,0,0.12)",
                          background: "rgba(0,0,0,0.03)"
                        }}
                      >
                        {feat.label_source}
                      </Typography>
                    )}
                  </Box>
                </TableCell>
                <TableCell>{a.similarity.toFixed(2)}</TableCell>
                <TableCell>{a.kg_node_id ?? "—"}</TableCell>
                <TableCell>
                  <Box
                    sx={{
                      width: 10,
                      height: 10,
                      borderRadius: "50%",
                      background: a.aligned ? palette.grounded.main : palette.ungrounded.main
                    }}
                  />
                </TableCell>
              </TableRow>
            );
          })}
        </TableBody>
      </Table>
    </Box>
  );
}
