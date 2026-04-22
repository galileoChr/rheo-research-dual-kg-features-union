import { Box, Typography } from "@mui/material";
import { useRheoTheme } from "../hooks/useRheoTheme";
import type { Segment } from "../types";

type Props = { segments: Segment[]; aggregate: number };

export function SpectrumMeter({ segments, aggregate }: Props) {
  const palette = useRheoTheme();
  return (
    <Box>
      <Box
        sx={{
          mt: 1.5,
          height: 12,
          borderRadius: 8,
          background: `linear-gradient(90deg, ${palette.ungrounded.main} 0%, ${palette.partial.main} 50%, ${palette.grounded.main} 100%)`,
          position: "relative",
        }}
      >
        {segments.map((seg) => (
          <Box
            key={seg.id}
            sx={{
              position: "absolute",
              top: -4,
              left: `${Math.round(seg.grounding_score * 100)}%`,
              width: 10,
              height: 10,
              borderRadius: "50%",
              background: palette.card,
              border: `2px solid ${palette.neutral.main}`,
              transform: "translateX(-50%)",
            }}
          />
        ))}
      </Box>
      <Typography variant="body2" sx={{ mt: 1 }}>
        Aggregate grounding: {Math.round(aggregate * 100)}%
      </Typography>
    </Box>
  );
}
