import { Box, Typography } from "@mui/material";
import { PipelineResult } from "../types";
import SegmentCard from "./SegmentCard";

interface ResponseViewProps {
  data: PipelineResult;
}

const ResponseView = ({ data }: ResponseViewProps) => {
  return (
    <Box display="flex" flexDirection="column" gap={2}>
      <Typography variant="subtitle2" color="text.secondary">
        Annotated response
      </Typography>
      <Typography variant="body1" color="text.primary" sx={{ mb: 1 }}>
        {data.response}
      </Typography>
      <Box display="flex" flexDirection="column" gap={2}>
        {data.segments.map((segment) => (
          <SegmentCard key={segment.id} segment={segment} />
        ))}
      </Box>
    </Box>
  );
};

export default ResponseView;
