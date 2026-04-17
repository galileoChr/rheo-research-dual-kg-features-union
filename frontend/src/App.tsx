import { Box, Container, Typography } from "@mui/material";
import { useState } from "react";
import { generate, ground } from "./api";
import type { PipelineResult } from "./types";
import { PromptInput } from "./components/PromptInput";
import { LoadingState } from "./components/LoadingState";
import { SpectrumMeter } from "./components/SpectrumMeter";
import { ResponseView } from "./components/ResponseView";
import { MethodologyPanel } from "./components/MethodologyPanel";

const DEFAULT_PROMPT =
  "A 67-year-old male presents with fever, hypotension, tachycardia, and elevated lactate. " +
  "Blood cultures are pending. What is the likely diagnosis and recommended management?";

export default function App() {
  const [prompt, setPrompt] = useState(DEFAULT_PROMPT);
  const [loading, setLoading] = useState(false);
  const [step, setStep] = useState(0);
  const [result, setResult] = useState<PipelineResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const onAnalyze = async () => {
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      setStep(0);
      const gen = await generate(prompt);
      setStep(2);
      const res = await ground(gen);
      setStep(3);
      setResult(res);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <Container maxWidth="md" sx={{ py: 4 }}>
      <PromptInput prompt={prompt} onChange={setPrompt} onAnalyze={onAnalyze} loading={loading} />
      {loading && <LoadingState activeStep={step} />}
      {error && (
        <Typography color="error" sx={{ mt: 2 }}>
          {error}
        </Typography>
      )}
      {result && (
        <Box sx={{ mt: 3 }}>
          <SpectrumMeter segments={result.segments} aggregate={result.aggregate_grounding} />
          <ResponseView result={result} />
          <MethodologyPanel />
        </Box>
      )}
    </Container>
  );
}

