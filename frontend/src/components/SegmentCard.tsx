import { Box, Card, CardContent, Collapse, IconButton, Typography } from "@mui/material";
import ExpandMoreIcon from "@mui/icons-material/ExpandMore";
import { useState } from "react";
import { Segment } from "../types";
import ReasoningTrace from "./ReasoningTrace";

interface SegmentCardProps {
  segment: Segment;
}

const SegmentCard = ({ segment }: SegmentCardProps) => {
  const [open, setOpen] = useState(false);

  const color = segment.grounding_score >= 0.75 ? "#0F6E56" : segment.grounding_score >= 0.45 ? "#854F0B" : "#A32D2D";

  return (
    <Card sx={{ borderLeft: `4px solid ${color}` }}>
      <CardContent>
        <Box display="flex" justifyContent="space-between" alignItems="center">
          <Box>
            <Typography variant="subtitle2" color="text.secondary">
              {segment.label}
            </Typography>
            <Typography variant="body1" fontWeight={500}>
              {segment.text}
            </Typography>
          </Box>
          <Box display="flex" alignItems="center" gap={1}>
            <Typography variant="subtitle1" fontWeight={600}>
              {(segment.grounding_score * 100).toFixed(0)}%
            </Typography>
            <IconButton onClick={() => setOpen((prev) => !prev)} size="small">
              <ExpandMoreIcon
                sx={{ transform: open ? "rotate(180deg)" : "rotate(0deg)", transition: "0.2s" }}
              />
            </IconButton>
          </Box>
        </Box>
        <Collapse in={open} timeout="auto" unmountOnExit>
          <Box mt={2} display="flex" flexDirection="column" gap={2}>
            <Typography variant="body2" color="text.secondary">
              {segment.interpretation}
            </Typography>
            <ReasoningTrace segment={segment} />
          </Box>
        </Collapse>
      </CardContent>
    </Card>
  );
};

export default SegmentCard;
