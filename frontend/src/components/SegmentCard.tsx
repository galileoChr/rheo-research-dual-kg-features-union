import { Box, Card, CardContent, Collapse, IconButton, Typography } from "@mui/material";
import ExpandMoreIcon from "@mui/icons-material/ExpandMore";
import { useState } from "react";
import type { Segment } from "../types";
import { useRheoTheme } from "../hooks/useRheoTheme";
import { ReasoningTrace } from "./ReasoningTrace";

type Props = { segment: Segment };

export function SegmentCard({ segment }: Props) {
  const palette = useRheoTheme();
  const [open, setOpen] = useState(false);

  function borderColor(score: number) {
    if (score >= 0.75) return palette.grounded.main;
    if (score >= 0.45) return palette.partial.main;
    return palette.ungrounded.main;
  }

  return (
    <Card sx={{ borderLeft: `4px solid ${borderColor(segment.grounding_score)}`, mb: 2 }}>
      <CardContent>
        <Box sx={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <Box>
            <Typography variant="subtitle1">{segment.label}</Typography>
            <Typography variant="body2" color="text.secondary">
              {Math.round(segment.grounding_score * 100)}% grounded
            </Typography>
          </Box>
          <IconButton onClick={() => setOpen((v) => !v)}>
            <ExpandMoreIcon
              sx={{
                transform: open ? "rotate(180deg)" : "rotate(0deg)",
                transition: "transform 0.2s",
              }}
            />
          </IconButton>
        </Box>
        <Typography variant="body1" sx={{ mt: 1 }}>
          {segment.text}
        </Typography>
        <Collapse in={open} unmountOnExit>
          <Typography variant="body2" sx={{ mt: 2 }}>
            {segment.interpretation}
          </Typography>
          <ReasoningTrace
            alignments={segment.alignments}
            features={segment.features}
            kgPath={segment.kg_path}
          />
        </Collapse>
      </CardContent>
    </Card>
  );
}
