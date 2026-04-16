import { Box, Button, Collapse, Typography } from "@mui/material";
import { useState } from "react";

const MethodologyPanel = () => {
  const [open, setOpen] = useState(false);

  return (
    <Box>
      <Button size="small" onClick={() => setOpen((prev) => !prev)}>
        {open ? "Hide methodology" : "Show methodology"}
      </Button>
      <Collapse in={open}>
        <Box mt={2} display="flex" flexDirection="column" gap={1}>
          <Typography variant="body2" color="text.secondary">
            Grounding score combines alignment rate with entropy-based concentration and a
            graph-coherence bonus (aligned nodes within 2 hops boost the score).
          </Typography>
          <Typography variant="body2" color="text.secondary">
            Thesis: model features lie on a continuous spectrum between verifiable clinical
            knowledge and statistical memory. High grounding indicates structured reasoning.
          </Typography>
        </Box>
      </Collapse>
    </Box>
  );
};

export default MethodologyPanel;
