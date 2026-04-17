import { Box, Typography } from "@mui/material";
import type { PipelineResult } from "../types";
import { SegmentCard } from "./SegmentCard";

export function ResponseView({ result }: { result: PipelineResult }) {
  return (
    <Box sx={{ mt: 3 }}>
      <Typography variant="h6">Annotated Response</Typography>
      {result.segments.map((seg) => (
        <SegmentCard key={seg.id} segment={seg} />
      ))}
    </Box>
  );
}

