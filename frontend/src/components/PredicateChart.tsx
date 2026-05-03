import { Box, Typography } from "@mui/material";
import { useRheoTheme } from "../hooks/useRheoTheme";

// Predicates that exist in our extraction vocabulary
const EXTRACTION_PREDICATES = [
  "IS_A", "FINDING_SITE", "ASSOCIATED_MORPHOLOGY", "CAUSATIVE_AGENT",
  "HAS_ACTIVE_INGREDIENT", "METHOD", "TREATS", "CONTRAINDICATES",
  "HAS_CLINICAL_FINDING", "OCCURS_IN", "SEVERITY", "RISK_FACTOR_FOR",
  "INDICATES", "DIAGNOSED_BY",
];

// Predicates that appear in SNOMED motif patterns (from our vocabulary coverage analysis)
const MOTIF_COVERED = new Set([
  "IS_A", "FINDING_SITE", "ASSOCIATED_MORPHOLOGY", "CAUSATIVE_AGENT",
  "HAS_ACTIVE_INGREDIENT", "METHOD", "HAS_CLINICAL_FINDING",
]);

interface PredicateChartProps {
  predicateDist: Record<string, number>;
}

export function PredicateChart({ predicateDist }: PredicateChartProps) {
  const palette = useRheoTheme();
  const maxCount = Math.max(...Object.values(predicateDist), 1);

  return (
    <Box>
      <Box sx={{ display: "flex", gap: 2, mb: 2, flexWrap: "wrap" }}>
        <Box sx={{ display: "flex", alignItems: "center", gap: 0.75 }}>
          <Box sx={{ width: 10, height: 10, borderRadius: "50%", bgcolor: "#0f6e56" }} />
          <Typography variant="caption" color="text.secondary">Motif-covered (SNOMED)</Typography>
        </Box>
        <Box sx={{ display: "flex", alignItems: "center", gap: 0.75 }}>
          <Box sx={{ width: 10, height: 10, borderRadius: "50%", bgcolor: "#e8943a" }} />
          <Typography variant="caption" color="text.secondary">Gap — needs DrugBank / ICD / clinical corpus</Typography>
        </Box>
      </Box>
      <Box sx={{ display: "flex", flexDirection: "column", gap: 0.75 }}>
        {EXTRACTION_PREDICATES.map((pred) => {
          const count = predicateDist[pred] ?? 0;
          const covered = MOTIF_COVERED.has(pred);
          const barWidth = count > 0 ? Math.max(4, (count / maxCount) * 100) : 0;
          return (
            <Box key={pred} sx={{ display: "flex", alignItems: "center", gap: 1.5 }}>
              <Typography
                variant="caption"
                sx={{
                  fontFamily: "monospace",
                  fontWeight: 600,
                  minWidth: 200,
                  fontSize: 11,
                  color: covered ? "#0f6e56" : "#e8943a",
                }}
              >
                {pred}
              </Typography>
              <Box
                sx={{
                  height: 14,
                  width: `${barWidth}%`,
                  minWidth: count > 0 ? 4 : 0,
                  maxWidth: "100%",
                  bgcolor: covered ? "#0f6e56" : "#e8943a",
                  borderRadius: 0.5,
                  opacity: 0.75,
                  transition: "width 0.3s",
                }}
              />
              {count > 0 && (
                <Typography variant="caption" color="text.secondary" sx={{ fontSize: 10 }}>
                  {count}
                </Typography>
              )}
              {!covered && (
                <Typography variant="caption" sx={{ color: "#e8943a", fontSize: 9, fontStyle: "italic" }}>
                  gap
                </Typography>
              )}
            </Box>
          );
        })}
      </Box>
    </Box>
  );
}
