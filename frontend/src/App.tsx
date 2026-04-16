import { Box, Container, Divider, Paper, Typography } from "@mui/material";
import { useEffect, useMemo, useState } from "react";
import PromptInput from "./components/PromptInput";
import SpectrumMeter from "./components/SpectrumMeter";
import ResponseView from "./components/ResponseView";
import ArchitectureGraph from "./components/ArchitectureGraph";
import MethodologyPanel from "./components/MethodologyPanel";
import KnowledgeGraphView from "./components/KnowledgeGraphView";
import { fetchSubgraph } from "./api";
import { KGSubgraph } from "./types";
import { useGrounding } from "./hooks/useGrounding";

const DEFAULT_PROMPT = "Assess sepsis with hypotension and elevated lactate.";

const App = () => {
  const [prompt, setPrompt] = useState(DEFAULT_PROMPT);
  const { data, status, error, run } = useGrounding();
  const [subgraph, setSubgraph] = useState<KGSubgraph | null>(null);

  const aggregate = useMemo(() => data?.aggregate_grounding ?? 0, [data]);

  useEffect(() => {
    if (!data) return;
    fetchSubgraph("sepsis", 2)
      .then((result) => setSubgraph(result))
      .catch(() => setSubgraph(null));
  }, [data]);

  return (
    <Container maxWidth="md" sx={{ py: 6 }}>
      <Box display="flex" flexDirection="column" gap={4}>
        <Box>
          <Typography variant="overline" color="text.secondary">
            Dual-KG Grounding Demo
          </Typography>
          <Typography variant="h4" fontWeight={600}>
            Clinical Grounding Spectrum
          </Typography>
          <Typography variant="body1" color="text.secondary" sx={{ mt: 1 }}>
            Evaluate how SAE features align with a verified sepsis knowledge graph.
          </Typography>
        </Box>

        <Paper sx={{ p: 3 }}>
          <PromptInput
            prompt={prompt}
            onPromptChange={setPrompt}
            onAnalyze={() => run({ prompt, model: "mock", threshold: 0.45, top_k: 10 })}
            loading={status === "loading"}
          />
          {error && (
            <Typography color="error" sx={{ mt: 2 }}>
              {error}
            </Typography>
          )}
        </Paper>

        {data && (
          <Box display="flex" flexDirection="column" gap={3}>
            <Paper sx={{ p: 3 }}>
              <SpectrumMeter aggregate={aggregate} segments={data.segments} />
            </Paper>

            {subgraph && (
              <Paper sx={{ p: 3 }}>
                <KnowledgeGraphView nodes={subgraph.nodes} segments={data.segments} />
              </Paper>
            )}

            <Paper sx={{ p: 3 }}>
              <ArchitectureGraph />
            </Paper>

            <Paper sx={{ p: 3 }}>
              <ResponseView data={data} />
            </Paper>

            <Divider />

            <MethodologyPanel />
          </Box>
        )}
      </Box>
    </Container>
  );
};

export default App;
