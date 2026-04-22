import DeleteOutlineIcon from "@mui/icons-material/DeleteOutline";
import HistoryIcon from "@mui/icons-material/History";
import RestoreIcon from "@mui/icons-material/Restore";
import {
  Box,
  Button,
  IconButton,
  Paper,
  Tooltip,
  Typography,
} from "@mui/material";
import type { HistoryEntry } from "../hooks/useAnalysisHistory";

interface Props {
  history: HistoryEntry[];
  onLoad: (entry: HistoryEntry) => void;
  onDelete: (id: string) => void;
  onClearAll: () => void;
}

function relativeTime(iso: string): string {
  const diffMs = Date.now() - new Date(iso).getTime();
  const mins = Math.floor(diffMs / 60_000);
  if (mins < 1) return "just now";
  if (mins < 60) return `${mins}m ago`;
  const hrs = Math.floor(mins / 60);
  if (hrs < 24) return `${hrs}h ago`;
  const days = Math.floor(hrs / 24);
  if (days < 7) return `${days}d ago`;
  return new Date(iso).toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

function groundingChipColor(score: number) {
  if (score >= 0.75) return { bg: "#E1F5EE", text: "#0F6E56" };
  if (score >= 0.45) return { bg: "#FAEEDA", text: "#854F0B" };
  return { bg: "#FCEBEB", text: "#A32D2D" };
}

export default function HistoryPanel({ history, onLoad, onDelete, onClearAll }: Props) {
  if (history.length === 0) {
    return (
      <Box
        sx={{
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          justifyContent: "center",
          py: 12,
          gap: 2,
          color: "text.secondary",
        }}
      >
        <HistoryIcon sx={{ fontSize: 48, opacity: 0.25 }} />
        <Typography variant="body1" fontWeight={500} color="text.secondary">
          No analyses yet
        </Typography>
        <Typography variant="caption" color="text.secondary" sx={{ maxWidth: 320, textAlign: "center" }}>
          Run an analysis from the Analyze tab — results are cached locally so you can revisit them without re-running the pipeline.
        </Typography>
      </Box>
    );
  }

  return (
    <Box sx={{ maxWidth: 860 }}>
      {/* Header row */}
      <Box
        sx={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          mb: 2.5,
        }}
      >
        <Typography variant="body2" color="text.secondary">
          {history.length} saved {history.length === 1 ? "analysis" : "analyses"} · stored locally
        </Typography>
        <Button
          size="small"
          variant="text"
          color="inherit"
          startIcon={<DeleteOutlineIcon sx={{ fontSize: 15 }} />}
          onClick={onClearAll}
          sx={{
            fontSize: 12,
            color: "text.secondary",
            border: "none",
            "&:hover": { color: "#A32D2D", bgcolor: "#FCEBEB" },
          }}
        >
          Clear all
        </Button>
      </Box>

      {/* Entry list */}
      <Box sx={{ display: "flex", flexDirection: "column", gap: 1.5 }}>
        {history.map((entry) => {
          const grounding = entry.pipelineResult.aggregate_grounding;
          const chip = groundingChipColor(grounding);
          const segCount = entry.pipelineResult.segments.length;
          const layerSet = new Set(
            entry.generateResult.traced_tokens.flatMap((t) =>
              t.features.map((f) => f.layer)
            )
          );
          const featureCount = entry.generateResult.traced_tokens.reduce(
            (acc, t) => acc + t.features.length,
            0
          );

          return (
            <Paper
              key={entry.id}
              sx={{
                border: "1px solid rgba(0,0,0,0.08)",
                boxShadow: "none",
                borderRadius: 2.5,
                p: 2.5,
                display: "flex",
                gap: 2,
                alignItems: "flex-start",
                cursor: "pointer",
                transition: "border-color 0.15s, box-shadow 0.15s",
                "&:hover": {
                  borderColor: "rgba(0,0,0,0.16)",
                  boxShadow: "0 2px 8px rgba(0,0,0,0.06)",
                },
              }}
              onClick={() => onLoad(entry)}
            >
              {/* Left: prompt + meta */}
              <Box sx={{ flex: 1, minWidth: 0 }}>
                <Typography
                  variant="body2"
                  fontWeight={500}
                  color="text.primary"
                  sx={{
                    display: "-webkit-box",
                    WebkitLineClamp: 2,
                    WebkitBoxOrient: "vertical",
                    overflow: "hidden",
                    lineHeight: 1.55,
                    mb: 1.25,
                  }}
                >
                  {entry.prompt}
                </Typography>

                {/* Meta chips */}
                <Box sx={{ display: "flex", gap: 1, flexWrap: "wrap", alignItems: "center" }}>
                  {/* Grounding */}
                  <Box
                    sx={{
                      px: 1,
                      py: 0.2,
                      borderRadius: 1,
                      bgcolor: chip.bg,
                      color: chip.text,
                      fontSize: 11,
                      fontWeight: 600,
                    }}
                  >
                    {Math.round(grounding * 100)}% grounded
                  </Box>

                  {/* Segments */}
                  <Box sx={{ px: 1, py: 0.2, borderRadius: 1, bgcolor: "#F4F3EF", fontSize: 11, color: "#5F5E5A" }}>
                    {segCount} segment{segCount !== 1 ? "s" : ""}
                  </Box>

                  {/* Feature count */}
                  <Box sx={{ px: 1, py: 0.2, borderRadius: 1, bgcolor: "#EDF3FB", fontSize: 11, color: "#185FA5" }}>
                    {featureCount} features · {layerSet.size} layer{layerSet.size !== 1 ? "s" : ""}
                  </Box>

                  {/* Model */}
                  {entry.model_used && (
                    <Box
                      sx={{
                        px: 1,
                        py: 0.2,
                        borderRadius: 1,
                        bgcolor: "#F4F3EF",
                        fontSize: 11,
                        color: "#5F5E5A",
                        fontFamily: "'JetBrains Mono', monospace",
                      }}
                    >
                      {entry.model_used}
                    </Box>
                  )}

                  {/* Timestamp */}
                  <Typography variant="caption" color="text.secondary" sx={{ ml: "auto" }}>
                    {relativeTime(entry.timestamp)}
                  </Typography>
                </Box>
              </Box>

              {/* Right: actions */}
              <Box
                sx={{ display: "flex", flexDirection: "column", gap: 0.5, flexShrink: 0 }}
                onClick={(e) => e.stopPropagation()}
              >
                <Tooltip title="Load this analysis" placement="left">
                  <IconButton
                    size="small"
                    onClick={() => onLoad(entry)}
                    sx={{
                      color: "#185FA5",
                      bgcolor: "#EDF3FB",
                      borderRadius: 1.5,
                      "&:hover": { bgcolor: "#D4E8F7" },
                    }}
                  >
                    <RestoreIcon sx={{ fontSize: 16 }} />
                  </IconButton>
                </Tooltip>
                <Tooltip title="Remove from history" placement="left">
                  <IconButton
                    size="small"
                    onClick={() => onDelete(entry.id)}
                    sx={{
                      color: "#888780",
                      borderRadius: 1.5,
                      "&:hover": { color: "#A32D2D", bgcolor: "#FCEBEB" },
                    }}
                  >
                    <DeleteOutlineIcon sx={{ fontSize: 16 }} />
                  </IconButton>
                </Tooltip>
              </Box>
            </Paper>
          );
        })}
      </Box>

      <Typography
        variant="caption"
        color="text.secondary"
        display="block"
        sx={{ mt: 3, textAlign: "center" }}
      >
        Stored in browser localStorage · up to 20 entries · database persistence coming once auth is set up
      </Typography>
    </Box>
  );
}
