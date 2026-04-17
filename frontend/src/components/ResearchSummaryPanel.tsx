import { Box, Button, Collapse, Typography } from "@mui/material";
import { useState } from "react";

const ResearchSummaryPanel = () => {
  const [open, setOpen] = useState(true);

  return (
    <Box>
      <Button size="small" onClick={() => setOpen((prev) => !prev)}>
        {open ? "Hide research summary" : "Show research summary"}
      </Button>
      <Collapse in={open}>
        <Box mt={2} display="flex" flexDirection="column" gap={2}>
          <Box>
            <Typography variant="subtitle2" color="#5F5E5A" gutterBottom>
              What This Demo Shows
            </Typography>
            <Typography variant="body2" color="#2C2C2A">
              We visualize how an LLM’s internal features trace a clinical reasoning chain and
              how strongly each step aligns with verified medical concepts. The contribution is
              a grounding signal: concentrated alignments (low entropy) indicate structured
              clinical reasoning, while scattered alignments indicate statistical memory.
            </Typography>
          </Box>

          <Box>
            <Typography variant="subtitle2" color="#5F5E5A" gutterBottom>
              Data Source Map
            </Typography>
            <Typography variant="body2" color="#2C2C2A">
              SNOMED‑CT, ICD‑10, LOINC, and DrugBank codes are manually curated into
              <code> domain_kg.json</code> from their public browsers. SAE features come from
              circuit‑tracing (Modal GPU ready). Embeddings are computed with
              sentence‑transformers (all‑MiniLM‑L6‑v2) and cosine similarity.
            </Typography>
          </Box>

          <Box>
            <Typography variant="subtitle2" color="#5F5E5A" gutterBottom>
              Clinician / Researcher Journey
            </Typography>
            <Typography variant="body2" color="#2C2C2A">
              1) Enter a clinical prompt. 2) The system extracts feature activations and aligns
              them to the Domain KG. 3) The attribution graph renders the reasoning chain.
              4) The grounding spectrum summarizes alignment density and highlights ungrounded
              features. 5) The verified pathway panel shows the SNOMED subgraph that supports
              the main diagnosis.
            </Typography>
          </Box>

          <Box>
            <Typography variant="subtitle2" color="#5F5E5A" gutterBottom>
              Why Segment Reasoning
            </Typography>
            <Typography variant="body2" color="#2C2C2A">
              Clinicians think in decision units, not tokens. Segment‑level grounding makes it
              obvious which parts of a response are well supported and which need verification.
            </Typography>
          </Box>

          <Box>
            <Typography variant="subtitle2" color="#5F5E5A" gutterBottom>
              Why Entropy Matters
            </Typography>
            <Typography variant="body2" color="#2C2C2A">
              Entropy of the alignment distribution captures whether features converge on a
              tight clinical pathway (low entropy) or scatter across unrelated concepts (high
              entropy). That’s the proxy for structured reasoning vs. pattern completion.
            </Typography>
          </Box>
        </Box>
      </Collapse>
    </Box>
  );
};

export default ResearchSummaryPanel;
