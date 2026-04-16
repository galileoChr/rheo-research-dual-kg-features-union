import { Box, Typography } from "@mui/material";
import { Segment } from "../types";

interface SpectrumMeterProps {
  aggregate: number;
  segments: Segment[];
}

const SpectrumMeter = ({ aggregate, segments }: SpectrumMeterProps) => {
  return (
    <Box>
      <Box display="flex" justifyContent="space-between" alignItems="center" mb={1}>
        <Typography variant="subtitle2" color="text.secondary">
          Grounding spectrum
        </Typography>
        <Typography variant="h5" fontWeight={600}>
          {(aggregate * 100).toFixed(0)}%
        </Typography>
      </Box>
      <Box
        position="relative"
        height={14}
        borderRadius={8}
        sx={{
          background:
            "linear-gradient(90deg, #A32D2D 0%, #854F0B 50%, #0F6E56 100%)",
        }}
      >
        {segments.map((segment) => (
          <Box
            key={segment.id}
            position="absolute"
            top={-4}
            sx={{
              left: `${segment.grounding_score * 100}%`,
              transform: "translateX(-50%)",
              width: 10,
              height: 10,
              borderRadius: "50%",
              backgroundColor: "#FFFFFF",
              border: "2px solid #2C2C2A",
            }}
          />
        ))}
      </Box>
    </Box>
  );
};

export default SpectrumMeter;
