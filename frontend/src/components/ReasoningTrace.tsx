import {
  Box,
  Chip,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableRow,
  Typography,
  useMediaQuery,
  useTheme,
} from "@mui/material";
import type { Alignment, SAEFeature } from "../types";
import { useRheoTheme } from "../hooks/useRheoTheme";

type Props = {
  alignments: Alignment[];
  features: SAEFeature[];
  kgPath: string[];
};

export function ReasoningTrace({ alignments, features, kgPath }: Props) {
  const palette = useRheoTheme();
  const theme = useTheme();
  const isMobile = useMediaQuery(theme.breakpoints.down("sm"));

  return (
    <Box sx={{ mt: 2 }}>
      <Typography variant="subtitle2">KG Path</Typography>
      <Box sx={{ display: "flex", gap: 1, flexWrap: "wrap", mt: 1 }}>
        {kgPath.length === 0 ? (
          <Typography variant="body2" color="text.secondary">
            No reconstructed path yet.
          </Typography>
        ) : (
          kgPath.map((node, idx) => <Chip key={`${node}-${idx}`} label={node} size="small" />)
        )}
      </Box>

      <Typography variant="subtitle2" sx={{ mt: 2 }}>
        Feature Alignments
      </Typography>

      {isMobile ? (
        // Mobile: card stack instead of table
        <Box sx={{ display: "flex", flexDirection: "column", gap: 1, mt: 1 }}>
          {alignments.map((a) => {
            const feat = features.find((f) => f.feature_id === a.feature_id);
            return (
              <Box
                key={a.feature_id}
                sx={{
                  p: 1.5,
                  borderRadius: 2,
                  border: `1px solid ${palette.border}`,
                  bgcolor: "background.paper",
                }}
              >
                <Typography variant="body2" fontWeight={500}>
                  {feat?.label ?? a.feature_id}
                </Typography>
                <Typography variant="caption" sx={{ fontFamily: "monospace", color: "text.secondary" }}>
                  {a.feature_id}
                </Typography>
                <Box sx={{ display: "flex", gap: 1, mt: 0.75, flexWrap: "wrap", alignItems: "center" }}>
                  <Typography variant="caption" color="text.secondary">
                    sim {a.similarity.toFixed(2)}
                  </Typography>
                  {a.kg_node_id && (
                    <Typography variant="caption" color="text.secondary">
                      → {a.kg_node_id}
                    </Typography>
                  )}
                  <Box
                    sx={{
                      width: 8,
                      height: 8,
                      borderRadius: "50%",
                      bgcolor: a.aligned ? palette.grounded.main : palette.ungrounded.main,
                    }}
                  />
                </Box>
              </Box>
            );
          })}
        </Box>
      ) : (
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
                    <Typography variant="body2">{feat?.label ?? a.feature_id}</Typography>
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
                            border: `1px solid ${palette.border}`,
                            bgcolor: palette.neutral.light,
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
                        bgcolor: a.aligned ? palette.grounded.main : palette.ungrounded.main,
                      }}
                    />
                  </TableCell>
                </TableRow>
              );
            })}
          </TableBody>
        </Table>
      )}
    </Box>
  );
}
