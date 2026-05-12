import ArticleIcon from "@mui/icons-material/Article";
import AutoGraphIcon from "@mui/icons-material/AutoGraph";
import FactCheckIcon from "@mui/icons-material/FactCheck";
import HubIcon from "@mui/icons-material/Hub";
import InfoOutlinedIcon from "@mui/icons-material/InfoOutlined";
import PsychologyAltIcon from "@mui/icons-material/PsychologyAlt";
import SchemaIcon from "@mui/icons-material/Schema";
import SearchIcon from "@mui/icons-material/Search";
import TimelineIcon from "@mui/icons-material/Timeline";
import { Analytics } from "@vercel/analytics/react";
import {
  Box,
  Chip,
  CircularProgress,
  Container,
  Divider,
  Tooltip,
  Typography,
  useMediaQuery,
  useTheme,
} from "@mui/material";
import { useEffect, useMemo, useState } from "react";
import type { DatasetId, LogicGraphData } from "./types";
import { DocumentLogicPanel } from "./components/DocumentLogicPanel";
import { StatCard } from "./components/StatCard";
import ThemeSwitcher from "./components/ThemeSwitcher";

const DATASETS: {
  id: DatasetId;
  label: string;
  badge?: string;
  domain?: string;
  subtitle: string;
  pmcid?: string;
  source_url?: string;
}[] = [
  {
    id: "synthetic",
    label: "Synthetic Guideline",
    subtitle: "Synthetic pneumonia guideline baseline",
  },
  {
    id: "hatton",
    label: "Hatton 2026",
    badge: "PMC",
    domain: "Pneumonia",
    subtitle: "Community-acquired pneumonia decision-support article",
    pmcid: "PMC13084861",
    source_url: "https://pmc.ncbi.nlm.nih.gov/articles/PMC13084861/",
  },
  {
    id: "antoon",
    label: "Antoon 2025",
    badge: "PMC",
    domain: "Pneumonia",
    subtitle: "Pediatric community-acquired pneumonia antibiotic-use article",
    pmcid: "PMC11957931",
    source_url: "https://pmc.ncbi.nlm.nih.gov/articles/PMC11957931/",
  },
  {
    id: "levy2008_sepsis_guidelines",
    label: "Sepsis Guidelines",
    badge: "PMC",
    domain: "Sepsis",
    subtitle: "Surviving Sepsis Campaign guideline text",
    pmcid: "PMC2249616",
    source_url: "https://pmc.ncbi.nlm.nih.gov/articles/PMC2249616/",
  },
  {
    id: "weiss2020_pediatric_sepsis",
    label: "Pediatric Sepsis",
    badge: "PMC",
    domain: "Sepsis",
    subtitle: "Sparse abstract-only pediatric sepsis document",
    pmcid: "PMC7597755",
    source_url: "https://pmc.ncbi.nlm.nih.gov/articles/PMC7597755/",
  },
  {
    id: "reddy2024_hfpef",
    label: "HFpEF Management",
    badge: "PMC",
    domain: "Heart Failure",
    subtitle: "Heart failure management guideline review",
    pmcid: "PMC11537231",
    source_url: "https://pmc.ncbi.nlm.nih.gov/articles/PMC11537231/",
  },
  {
    id: "kalantar2023_ckd",
    label: "CKD Guidelines",
    badge: "PMC",
    domain: "Kidney",
    subtitle: "Chronic kidney disease guideline review",
    pmcid: "PMC10256423",
    source_url: "https://pmc.ncbi.nlm.nih.gov/articles/PMC10256423/",
  },
  {
    id: "pastori2022_afib",
    label: "AF Thromboprophylaxis",
    badge: "PMC",
    domain: "Cardiology",
    subtitle: "Survey of guideline and risk-tool use in atrial fibrillation",
    pmcid: "PMC9324914",
    source_url: "https://pmc.ncbi.nlm.nih.gov/articles/PMC9324914/",
  },
  {
    id: "saha2025_cardiovascular",
    label: "Cardiovascular 2025",
    badge: "PMC",
    domain: "Cardiology",
    subtitle: "Cardiovascular guideline document",
    pmcid: "PMC12971116",
    source_url: "https://pmc.ncbi.nlm.nih.gov/articles/PMC12971116/",
  },
];

function SectionHeader({ label, description }: { label: string; description?: string }) {
  return (
    <Box sx={{ mb: 2.5 }}>
      <Typography
        variant="overline"
        sx={{
          fontSize: 10.5,
          letterSpacing: "0.1em",
          fontWeight: 800,
          color: "text.secondary",
          lineHeight: 1,
        }}
      >
        {label}
      </Typography>
      {description && (
        <Typography variant="body2" color="text.secondary" display="block" sx={{ mt: 0.5, maxWidth: 980 }}>
          {description}
        </Typography>
      )}
    </Box>
  );
}

function WorkflowCard({
  step,
  title,
  body,
  icon,
}: {
  step: string;
  title: string;
  body: string;
  icon: React.ReactNode;
}) {
  const theme = useTheme();
  return (
    <Box sx={{ p: { xs: 1.5, sm: 2 }, border: `1px solid ${theme.rheo.border}`, bgcolor: "background.paper", minHeight: { xs: "auto", md: 142 } }}>
      <Box sx={{ display: "flex", alignItems: "center", gap: 1, mb: 1 }}>
        <Box sx={{ color: theme.rheo.features.main, display: "flex" }}>{icon}</Box>
        <Typography variant="caption" sx={{ fontWeight: 900, color: "text.secondary", textTransform: "uppercase" }}>
          {step}
        </Typography>
      </Box>
      <Typography variant="body2" sx={{ fontWeight: 800, mb: 0.75 }}>
        {title}
      </Typography>
      <Typography variant="caption" color="text.secondary" sx={{ display: "block", lineHeight: 1.55 }}>
        {body}
      </Typography>
    </Box>
  );
}

async function loadLogicData(id: DatasetId): Promise<LogicGraphData> {
  const base = `/logic-from-text/${id}`;
  const [summary, chains, graph] = await Promise.all([
    fetch(`${base}/logic_summary.json`).then((r) => r.json()),
    fetch(`${base}/logic_chains.json`).then((r) => r.json()),
    fetch(`${base}/logic_graph.json`).then((r) => r.json()),
  ]);
  return { summary, chains, graph };
}

export default function App() {
  const [dataset, setDataset] = useState<DatasetId>("pastori2022_afib");
  const [logicData, setLogicData] = useState<LogicGraphData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const theme = useTheme();
  const isMobile = useMediaQuery(theme.breakpoints.down("sm"));

  const selectedDataset = useMemo(() => DATASETS.find((item) => item.id === dataset) ?? DATASETS[0], [dataset]);
  const dominantChainType = logicData
    ? Object.entries(logicData.summary.chain_types).sort((a, b) => b[1] - a[1])[0]?.[0]?.replace(/_/g, " ") ?? "none"
    : "loading";

  useEffect(() => {
    setLogicData(null);
    setError(null);
    loadLogicData(dataset).then(setLogicData).catch((err) => setError(err.message));
  }, [dataset]);

  return (
    <>
    <Box sx={{ bgcolor: "background.default", minHeight: "100vh" }}>
      <Box
        sx={{
          borderBottom: `1px solid ${theme.rheo.border}`,
          bgcolor: "background.paper",
          px: { xs: 2, sm: 3, md: 5 },
          py: { xs: 1.75, md: 2.5 },
        }}
      >
        <Box sx={{ display: "flex", alignItems: "flex-start", justifyContent: "space-between", gap: { xs: 1.5, sm: 2 } }}>
          <Box sx={{ display: "flex", alignItems: "flex-start", gap: { xs: 1.25, sm: 1.75 }, minWidth: 0 }}>
            <Box
              component="img"
              src="/doc-logic-logo.svg"
              alt="Document Logic Graphs"
              sx={{
                width: { xs: 36, sm: 44 },
                height: { xs: 36, sm: 44 },
                flex: "0 0 auto",
                border: `1px solid ${theme.rheo.border}`,
                bgcolor: "background.default",
              }}
            />
            <Box sx={{ minWidth: 0 }}>
            <Typography
              variant={isMobile ? "h6" : "h5"}
              fontWeight={800}
              sx={{ letterSpacing: 0, lineHeight: 1.15, pr: { xs: 0.5, sm: 0 } }}
            >
              Document-Logic Graphs for Explainable Medical AI
            </Typography>
            <Typography
              variant="body2"
              color="text.secondary"
              sx={{ mt: 0.75, maxWidth: 940, lineHeight: 1.6, fontSize: { xs: 12.5, sm: 14 } }}
            >
              A research demo for turning retrieved clinical text into auditable reasoning paths: sentence frames,
              bridge edges, document-logic chains, and provenance that can support LLM-generated clinical claims.
            </Typography>
            </Box>
          </Box>
          <ThemeSwitcher />
        </Box>
      </Box>

      <Box
        sx={{
          bgcolor: "background.paper",
          borderBottom: `1px solid ${theme.rheo.border}`,
          px: { xs: 0, sm: 3, md: 5 },
          py: { xs: 1, sm: 1.25 },
          display: "flex",
          alignItems: "center",
          gap: 1.25,
          flexWrap: { xs: "nowrap", sm: "wrap" },
          overflowX: { xs: "auto", sm: "visible" },
          WebkitOverflowScrolling: "touch",
          scrollbarWidth: "none",
          "&::-webkit-scrollbar": { display: "none" },
        }}
      >
        <ArticleIcon sx={{ fontSize: 15, color: "text.secondary", ml: { xs: 2, sm: 0 }, flex: "0 0 auto" }} />
        <Typography variant="caption" color="text.secondary" sx={{ fontWeight: 800, fontSize: 11, flex: "0 0 auto" }}>
          Source document:
        </Typography>
        {DATASETS.map(({ id, label, badge, domain }) => {
          const active = dataset === id;
          return (
            <Tooltip key={id} title={domain ?? ""} placement="bottom" arrow disableHoverListener={!domain}>
              <Chip
                label={
                  <Box sx={{ display: "flex", alignItems: "center", gap: 0.5 }}>
                    <span>{label}</span>
                    {badge && (
                      <Box
                        component="span"
                        sx={{
                          fontSize: 8,
                          fontWeight: 800,
                          px: 0.5,
                          py: 0.1,
                          bgcolor: active ? "rgba(255,255,255,0.25)" : theme.rheo.features.light,
                          color: active ? "inherit" : theme.rheo.features.main,
                          lineHeight: 1.4,
                        }}
                      >
                        {badge}
                      </Box>
                    )}
                  </Box>
                }
                size="small"
                onClick={() => setDataset(id)}
                sx={{
                  fontSize: 11,
                  height: 27,
                  flex: "0 0 auto",
                  bgcolor: active ? theme.rheo.grounded.main : "transparent",
                  color: active ? "#fff" : "text.secondary",
                  border: `1px solid ${active ? theme.rheo.grounded.main : theme.rheo.border}`,
                  cursor: "pointer",
                  fontWeight: active ? 700 : 500,
                  "& .MuiChip-label": { px: 1 },
                }}
              />
            </Tooltip>
          );
        })}
        {selectedDataset.source_url && (
          <Typography
            component="a"
            href={selectedDataset.source_url}
            target="_blank"
            rel="noopener noreferrer"
            variant="caption"
            sx={{
              ml: { xs: 0.5, sm: "auto" },
              mr: { xs: 2, sm: 0 },
              flex: "0 0 auto",
              fontSize: 10,
              color: theme.rheo.features.main,
              textDecoration: "none",
              fontWeight: 700,
            }}
          >
            Open {selectedDataset.pmcid ?? "source article"}
          </Typography>
        )}
      </Box>

      <Container maxWidth="xl" sx={{ py: { xs: 2.5, md: 4 }, px: { xs: 1.5, sm: 2, md: 4 } }}>
        {!logicData && !error && (
          <Box sx={{ display: "flex", justifyContent: "center", pt: 8 }}>
            <CircularProgress size={32} />
          </Box>
        )}

        {error && (
          <Box sx={{ p: 2, border: `1px solid ${theme.rheo.ungrounded.main}40`, bgcolor: theme.rheo.ungrounded.light }}>
            <Typography variant="body2" color="error">
              {error}
            </Typography>
          </Box>
        )}

        {logicData && (
          <Box sx={{ display: "flex", flexDirection: "column", gap: { xs: 2.5, md: 4 } }}>
            <Box
              sx={{
                display: "grid",
                gridTemplateColumns: { xs: "repeat(2, minmax(0, 1fr))", md: "repeat(4, minmax(0, 1fr))" },
                gap: { xs: 1, sm: 1.5, md: 2 },
              }}
            >
              <StatCard
                value={logicData.summary.frames}
                label="Sentence frames"
                sub={selectedDataset.subtitle}
                accent={theme.rheo.features.main}
              />
              <StatCard
                value={logicData.summary.edges}
                label="Bridge edges"
                sub="Role, anchor, adjacency, and lexical links"
              />
              <StatCard
                value={logicData.summary.chains}
                label="Candidate chains"
                sub={logicData.summary.chains === 100 ? "Top-100 cap reached" : "Uncapped count below top-100 cap"}
                accent={theme.rheo.grounded.main}
              />
              <StatCard value={dominantChainType} label="Dominant chain family" sub="Highest-frequency chain type" />
            </Box>

            <Box
              sx={{
                p: { xs: 2, md: 2.5 },
                border: `1px solid ${theme.rheo.border}`,
                bgcolor: "background.paper",
              }}
            >
              <Box sx={{ display: "grid", gridTemplateColumns: { xs: "1fr", md: "auto 1fr auto" }, gap: { xs: 1.5, md: 2 } }}>
                <SchemaIcon sx={{ display: { xs: "none", md: "block" }, fontSize: 24, color: theme.rheo.grounded.main, mt: 0.25 }} />
                <Box>
                  <Box
                    sx={{
                      display: "flex",
                      alignItems: { xs: "flex-start", sm: "center" },
                      justifyContent: "space-between",
                      gap: 1,
                      flexDirection: { xs: "column", sm: "row" },
                      mb: 0.75,
                    }}
                  >
                    <Box>
                      <Typography variant="body1" sx={{ fontWeight: 800, mb: 0.25 }}>
                        {selectedDataset.label}
                      </Typography>
                      <Typography variant="caption" color="text.secondary" sx={{ display: "block", lineHeight: 1.4 }}>
                        {selectedDataset.subtitle}
                      </Typography>
                    </Box>
                    {selectedDataset.source_url && (
                      <Typography
                        component="a"
                        href={selectedDataset.source_url}
                        target="_blank"
                        rel="noopener noreferrer"
                        variant="caption"
                        sx={{
                          display: "inline-flex",
                          alignItems: "center",
                          justifyContent: "center",
                          minHeight: 30,
                          px: 1.2,
                          border: `1px solid ${theme.rheo.features.main}55`,
                          color: theme.rheo.features.main,
                          bgcolor: theme.rheo.features.light,
                          textDecoration: "none",
                          fontWeight: 800,
                          flexShrink: 0,
                        }}
                      >
                        Source article: {selectedDataset.pmcid ?? "open"}
                      </Typography>
                    )}
                  </Box>
                  <Typography variant="body2" sx={{ fontWeight: 800, mb: 0.5 }}>
                    What this demo shows
                  </Typography>
                  <Typography variant="body2" color="text.secondary" sx={{ lineHeight: 1.65, fontSize: { xs: 12.5, sm: 14 } }}>
                    RAG retrieves relevant passages. This prototype compiles those passages into a graph of
                    sentence-level frames and bridge reasons, so an AI-generated claim can be inspected as a path
                    through source text rather than a citation alone.
                  </Typography>
                </Box>
                <Box sx={{ display: "flex", gap: 0.75, flexWrap: "wrap", alignContent: "flex-start" }}>
                  <Chip icon={<PsychologyAltIcon />} label="answer contracts" size="small" sx={{ fontSize: 10 }} />
                  <Chip icon={<HubIcon />} label="source provenance" size="small" sx={{ fontSize: 10 }} />
                  <Chip icon={<TimelineIcon />} label="reasoning paths" size="small" sx={{ fontSize: 10 }} />
                  <Chip icon={<AutoGraphIcon />} label="3D inspection" size="small" sx={{ fontSize: 10 }} />
                </Box>
              </Box>
            </Box>

            <Box>
              <SectionHeader
                label="How To Read This Demo"
                description="Start wide, then drill down. The numbers are map coordinates, not final clinical claims."
              />
              <Box sx={{ display: "grid", gridTemplateColumns: { xs: "1fr", sm: "repeat(2, 1fr)", md: "repeat(4, 1fr)" }, gap: 1.5 }}>
                <WorkflowCard
                  step="1 · choose"
                  title="Pick a source"
                  icon={<ArticleIcon sx={{ fontSize: 18 }} />}
                  body="Each article is compiled into sentence frames and bridge edges. Different article types produce different chain families."
                />
                <WorkflowCard
                  step="2 · orient"
                  title="Read the counters"
                  icon={<InfoOutlinedIcon sx={{ fontSize: 18 }} />}
                  body="100 chains means the top-100 candidate cap was reached. It does not mean 100 unique clinical conclusions."
                />
                <WorkflowCard
                  step="3 · inspect"
                  title="Use the 3D graph"
                  icon={<SearchIcon sx={{ fontSize: 18 }} />}
                  body="Click a sentence node or bridge. The graph dims unrelated context and surfaces nearby reasoning structure."
                />
                <WorkflowCard
                  step="4 · verify"
                  title="Trace the why"
                  icon={<FactCheckIcon sx={{ fontSize: 18 }} />}
                  body="A good answer should cite patient/query facts and document frames. Unsupported claims stay outside the contract."
                />
              </Box>
            </Box>

            <Box
              sx={{
                p: 2,
                border: `1px solid ${theme.rheo.border}`,
                bgcolor: theme.palette.mode === "dark" ? "rgba(255,255,255,0.025)" : "#f8fafc",
              }}
            >
              <Typography variant="body2" sx={{ fontWeight: 800, mb: 0.75 }}>
                What the system is allowed to claim
              </Typography>
              <Typography variant="body2" color="text.secondary" sx={{ lineHeight: 1.65, fontSize: { xs: 12.5, sm: 14 } }}>
                The graph is a grounding layer, not a clinician. It can say: this document contains a path from a
                method sentence to a result sentence to a gap sentence, with these bridge reasons. It cannot yet say:
                this treatment is clinically correct for this patient. That final step requires guideline-grade
                sources, patient-specific risk scoring, and contraindication review.
              </Typography>
            </Box>

            <Divider />

            <Box>
              <SectionHeader
                label="Document Logic Graph"
                description="Select an article above, inspect its sentence-frame graph, and click nodes or bridges to see how the document's local argument structure connects."
              />
              <DocumentLogicPanel data={logicData} />
            </Box>
          </Box>
        )}
      </Container>
    </Box>
    <Analytics />
    </>
  );
}
