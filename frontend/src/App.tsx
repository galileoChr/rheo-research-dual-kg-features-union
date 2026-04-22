import BoltIcon from "@mui/icons-material/Bolt";
import HistoryIcon from "@mui/icons-material/History";
import { Badge, Box, Chip, Container, Divider, Tab, Tabs, Typography, useMediaQuery, useTheme } from "@mui/material";
import { useState } from "react";
import { generate, ground } from "./api";
import { useAnalysisHistory } from "./hooks/useAnalysisHistory";
import type { GenerateResult, PipelineResult } from "./types";
import CircuitTracingGraph from "./components/CircuitTracingGraph";
import HistoryPanel from "./components/HistoryPanel";
import ThemeSwitcher from "./components/ThemeSwitcher";
import { LoadingState } from "./components/LoadingState";
import { MethodologyPanel } from "./components/MethodologyPanel";
import { PromptInput } from "./components/PromptInput";
import { RawJsonPanel } from "./components/RawJsonPanel";
import { ResponseView } from "./components/ResponseView";
import { SpectrumMeter } from "./components/SpectrumMeter";

const DEFAULT_PROMPT =
  "A 67-year-old male presents with fever, hypotension, tachycardia, and elevated lactate. " +
  "Blood cultures are pending. What is the likely diagnosis and recommended management?";

type TabId = "analyze" | "history";

function SectionHeader({ label, description }: { label: string; description?: string }) {
  return (
    <Box sx={{ mb: 2 }}>
      <Typography
        variant="overline"
        sx={{ fontSize: 10.5, letterSpacing: "0.1em", fontWeight: 700, color: "text.secondary", lineHeight: 1 }}
      >
        {label}
      </Typography>
      {description && (
        <Typography variant="caption" color="text.secondary" display="block" sx={{ mt: 0.25 }}>
          {description}
        </Typography>
      )}
    </Box>
  );
}

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>("analyze");
  const [prompt, setPrompt] = useState(DEFAULT_PROMPT);
  const [loading, setLoading] = useState(false);
  const [step, setStep] = useState(0);
  const [result, setResult] = useState<PipelineResult | null>(null);
  const [generateResult, setGenerateResult] = useState<GenerateResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [fromCache, setFromCache] = useState(false);

  const { history, addEntry, removeEntry, clearAll, findCached } = useAnalysisHistory();
  const theme = useTheme();
  const isMobile = useMediaQuery(theme.breakpoints.down("sm"));

  const onAnalyze = async () => {
    setError(null);
    setFromCache(false);

    // Cache hit — skip the pipeline entirely
    const cached = findCached(prompt);
    if (cached) {
      setGenerateResult(cached.generateResult);
      setResult(cached.pipelineResult);
      setFromCache(true);
      return;
    }

    setLoading(true);
    setResult(null);
    setGenerateResult(null);
    try {
      setStep(0);
      const gen = await generate(prompt);
      setGenerateResult(gen);
      setStep(2);
      const res = await ground(gen);
      setStep(3);
      setResult(res);
      addEntry(prompt, gen, res);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setLoading(false);
    }
  };

  const loadFromHistory = (entry: typeof history[number]) => {
    setPrompt(entry.prompt);
    setGenerateResult(entry.generateResult);
    setResult(entry.pipelineResult);
    setFromCache(true);
    setError(null);
    setActiveTab("analyze");
  };

  return (
    <Box sx={{ bgcolor: "background.default", minHeight: "100vh" }}>
      {/* ── Page header ───────────────────────────────────────────── */}
      <Box
        sx={{
          borderBottom: `1px solid ${theme.rheo.border}`,
          bgcolor: "background.paper",
          px: { xs: 2, sm: 3, md: 5 },
        }}
      >
        {/* Top row: brand + theme switcher */}
        <Box
          sx={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            pt: { xs: 1.5, sm: 2 },
            pb: { xs: 0.5, sm: 0 },
          }}
        >
          <Box>
            <Typography
              variant={isMobile ? "subtitle1" : "h6"}
              fontWeight={700}
              sx={{ letterSpacing: "-0.02em", lineHeight: 1.2 }}
            >
              Rheo Research
            </Typography>
            {!isMobile && (
              <Typography variant="caption" color="text.secondary" sx={{ letterSpacing: "0.04em" }}>
                Mechanistic interpretability · SAE circuit tracing · KG grounding
              </Typography>
            )}
          </Box>
          <ThemeSwitcher />
        </Box>

        {/* Bottom row: navigation tabs */}
        <Tabs
          value={activeTab}
          onChange={(_, v: TabId) => setActiveTab(v)}
          sx={{
            minHeight: 0,
            "& .MuiTab-root": {
              minHeight: { xs: 44, sm: 52 },
              fontSize: { xs: 12, sm: 13 },
              fontWeight: 500,
              textTransform: "none",
              letterSpacing: 0,
              px: { xs: 1.5, sm: 2 },
            },
          }}
        >
          <Tab
            value="analyze"
            label={isMobile ? "Analyze" : "Analyze"}
            icon={<BoltIcon sx={{ fontSize: 15 }} />}
            iconPosition="start"
          />
          <Tab
            value="history"
            label={
              <Badge
                badgeContent={history.length}
                max={20}
                color="default"
                sx={{
                  "& .MuiBadge-badge": {
                    fontSize: 10,
                    height: 16,
                    minWidth: 16,
                    bgcolor: theme.rheo.neutral.light,
                    color: "text.secondary",
                  },
                }}
              >
                History
              </Badge>
            }
            icon={<HistoryIcon sx={{ fontSize: 15 }} />}
            iconPosition="start"
          />
        </Tabs>
      </Box>

      {/* ── Tab content ───────────────────────────────────────────── */}
      <Container maxWidth="xl" sx={{ py: 4, px: { xs: 2, md: 4 } }}>

        {/* ── HISTORY TAB ──────────────────────────────────────── */}
        {activeTab === "history" && (
          <Box>
            <Box sx={{ mb: 3 }}>
              <Typography variant="overline" sx={{ fontSize: 10.5, letterSpacing: "0.1em", fontWeight: 700, color: "text.secondary" }}>
                Analysis History
              </Typography>
              <Typography variant="caption" color="text.secondary" display="block" sx={{ mt: 0.25 }}>
                Click any entry to restore it — results load instantly from cache, no re-analysis needed
              </Typography>
            </Box>
            <HistoryPanel
              history={history}
              onLoad={loadFromHistory}
              onDelete={removeEntry}
              onClearAll={clearAll}
            />
          </Box>
        )}

        {/* ── ANALYZE TAB ──────────────────────────────────────── */}
        {activeTab === "analyze" && (
          <>
            {/* Prompt */}
            <Box sx={{ maxWidth: 860, mb: 4 }}>
              <SectionHeader label="Prompt" description="Enter a clinical or research prompt to trace" />
              <PromptInput prompt={prompt} onChange={setPrompt} onAnalyze={onAnalyze} loading={loading} />
            </Box>

            {loading && <LoadingState activeStep={step} />}

            {error && (
              <Box sx={{ mt: 2, p: 2, borderRadius: 2, border: `1px solid ${theme.rheo.ungrounded.main}40`, bgcolor: theme.rheo.ungrounded.light, maxWidth: 860 }}>
                <Typography variant="body2" sx={{ color: theme.rheo.ungrounded.main }}>{error}</Typography>
              </Box>
            )}

            {result && generateResult && (
              <Box sx={{ display: "flex", flexDirection: "column", gap: 5 }}>

                {/* ── Circuit Trace ────────────────────────────── */}
                <Box>
                  <Box sx={{ display: "flex", alignItems: "center", gap: 1.5, mb: 2 }}>
                    <SectionHeader
                      label="Circuit Trace"
                      description="SAE feature activations across transformer layers — from completion tokens to grounded output segments"
                    />
                    {fromCache && (
                      <Chip
                        label="Loaded from cache"
                        size="small"
                        sx={{
                          fontSize: 10,
                          height: 20,
                          bgcolor: theme.rheo.features.light,
                          color: theme.rheo.features.main,
                          border: `1px solid ${theme.rheo.features.main}60`,
                          mb: 2,
                        }}
                      />
                    )}
                  </Box>
                  <CircuitTracingGraph generateResult={generateResult} pipelineResult={result} />
                </Box>

                <Divider sx={{ borderColor: "rgba(0,0,0,0.06)" }} />

                {/* ── Grounding Spectrum ───────────────────────── */}
                <Box sx={{ maxWidth: 860 }}>
                  <SectionHeader
                    label="Grounding Spectrum"
                    description="Per-segment grounding scores mapped to verified KG concepts"
                  />
                  <SpectrumMeter segments={result.segments} aggregate={result.aggregate_grounding} />
                </Box>

                <Divider sx={{ borderColor: "rgba(0,0,0,0.06)" }} />

                {/* ── Annotated Response ───────────────────────── */}
                <Box sx={{ maxWidth: 860 }}>
                  <SectionHeader
                    label="Annotated Response"
                    description="Model output segmented with grounding annotations and feature alignments"
                  />
                  <ResponseView result={result} />
                </Box>

                <Divider sx={{ borderColor: "rgba(0,0,0,0.06)" }} />

                {/* ── Methodology ──────────────────────────────── */}
                <Box sx={{ maxWidth: 860 }}>
                  <SectionHeader label="Methodology" />
                  <MethodologyPanel />
                </Box>

                <Divider sx={{ borderColor: "rgba(0,0,0,0.06)" }} />

                {/* ── JSON Export ──────────────────────────────── */}
                <Box sx={{ maxWidth: 860 }}>
                  <SectionHeader
                    label="JSON Export"
                    description="Raw pipeline data — copy or download for offline analysis"
                  />
                  <RawJsonPanel title="/generate response" filename="rheo_generate.json" data={generateResult} />
                  <RawJsonPanel title="/ground response" filename="rheo_ground.json" data={result} />
                </Box>

              </Box>
            )}
          </>
        )}

      </Container>
    </Box>
  );
}
