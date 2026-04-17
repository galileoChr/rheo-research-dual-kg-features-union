import {
  Accordion,
  AccordionDetails,
  AccordionSummary,
  Typography
} from "@mui/material";
import ExpandMoreIcon from "@mui/icons-material/ExpandMore";

export function MethodologyPanel() {
  return (
    <Accordion sx={{ mt: 3 }}>
      <AccordionSummary expandIcon={<ExpandMoreIcon />}>
        <Typography variant="subtitle1">Methodology</Typography>
      </AccordionSummary>
      <AccordionDetails>
        <Typography variant="body2">
          Grounding score combines alignment rate and entropy of feature-to-KG similarity
          distributions. Low entropy indicates coherent clinical reasoning; high entropy indicates
          diffuse feature activation. A subgraph coherence check adds a bonus if aligned nodes are
          connected within the KG.
        </Typography>
      </AccordionDetails>
    </Accordion>
  );
}

