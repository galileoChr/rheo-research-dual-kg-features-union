import { Box, Typography } from "@mui/material";
import { palette } from "../theme";
import type { Segment } from "../types";

type Props = {
  segments: Segment[];
  aggregate: number;
};

export function SpectrumMeter({ segments, aggregate }: Props) {
  return (
    <Box sx={{ mt: 3 }}>
      <Typography variant="h6">Grounding Spectrum</Typography>
      <Box
        sx={{
          mt: 1.5,
          height: 12,
          borderRadius: 8,
          background:
            "linear-gradient(90deg, #A32D2D 0%, #854F0B 50%, #0F6E56 100%)",
          position: "relative"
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
              transform: "translateX(-50%)"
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

