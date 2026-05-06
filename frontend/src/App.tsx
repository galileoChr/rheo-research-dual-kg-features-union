import AccountTreeIcon from "@mui/icons-material/AccountTree";
import VerifiedIcon from "@mui/icons-material/Verified";
import TableChartIcon from "@mui/icons-material/TableChart";
import BarChartIcon from "@mui/icons-material/BarChart";
import ScatterPlotIcon from "@mui/icons-material/ScatterPlot";
import ArticleIcon from "@mui/icons-material/Article";
import SchemaIcon from "@mui/icons-material/Schema";
import {
  Box,
  CircularProgress,
  Container,
  Divider,
  Tab,
  Tabs,
  Typography,
  useMediaQuery,
  useTheme,
  Chip,
  Tooltip,
} from "@mui/material";
import { useEffect, useState, lazy, Suspense } from "react";
import type { PipelineData, DatasetId, DatasetMeta } from "./types";
import type { LogicGraphData } from "./types";
import ThemeSwitcher from "./components/ThemeSwitcher";
import { StatCard } from "./components/StatCard";
import { ChainFlow } from "./components/ChainFlow";
import { TripleTable } from "./components/TripleTable";
import { ConstraintPanel } from "./components/ConstraintPanel";
import { PredicateChart } from "./components/PredicateChart";
import { DocumentLogicPanel } from "./components/DocumentLogicPanel";

const KnowledgeGraph3D = lazy(() =>
  import("./components/KnowledgeGraph3D").then((m) => ({ default: m.KnowledgeGraph3D }))
);

type TabId = "chains" | "logic" | "triples" | "constraints" | "coverage" | "graph3d";

const DATASETS: { id: DatasetId; label: string; badge?: string; domain?: string }[] = [
  { id: "synthetic",                  label: "Synthetic Guideline" },
  { id: "hatton",                     label: "Hatton 2026",          badge: "PMC", domain: "Pneumonia" },
  { id: "antoon",                     label: "Antoon 2025",          badge: "PMC", domain: "Pneumonia" },
  { id: "levy2008_sepsis_guidelines", label: "Sepsis Guidelines",    badge: "PMC", domain: "Sepsis" },
  { id: "weiss2020_pediatric_sepsis", label: "Pediatric Sepsis",     badge: "PMC", domain: "Sepsis" },
  { id: "reddy2024_hfpef",            label: "HFpEF Management",     badge: "PMC", domain: "Heart Failure" },
  { id: "kalantar2023_ckd",           label: "CKD Guidelines",       badge: "PMC", domain: "Kidney" },
  { id: "pastori2022_afib",           label: "AF Thromboprophylaxis",badge: "PMC", domain: "Cardiology" },
  { id: "saha2025_cardiovascular",    label: "Cardiovascular 2025",  badge: "PMC", domain: "Cardiology" },
];

function SectionHeader({ label, description }: { label: string; description?: string }) {
  return (
    <Box sx={{ mb: 2.5 }}>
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

async function loadSynthetic(): Promise<PipelineData> {
  const base = "/gm-vae";
  const [triples, chains, extraction, linking, chainStats, docGraph] = await Promise.all([
    fetch(`${base}/linked_triples.json`).then((r) => r.json()),
    fetch(`${base}/reasoning_chains.json`).then((r) => r.json()),
    fetch(`${base}/extraction_stats.json`).then((r) => r.json()),
    fetch(`${base}/linking_stats.json`).then((r) => r.json()),
    fetch(`${base}/chain_stats.json`).then((r) => r.json()),
    fetch(`${base}/doc_graph_stats.json`).then((r) => r.json()),
  ]);
  return { triples, chains, extraction, linking, chainStats, docGraph };
}

async function loadRealDataset(id: Exclude<DatasetId, "synthetic">): Promise<PipelineData> {
  const base = `/gm-vae/${id}`;
  const safeJson = (r: Response) => r.ok ? r.json() : null;
  const [triples, chains, chainStats, chainDetails, meta] = await Promise.all([
    fetch(`${base}/linked_triples.json`).then((r) => r.json()),
    fetch(`${base}/reasoning_chains.json`).then((r) => r.json()),
    fetch(`${base}/chain_stats.json`).then((r) => r.json()),
    fetch(`${base}/chain_details.json`).then(safeJson),
    fetch(`${base}/meta.json`).then((r) => r.json() as Promise<DatasetMeta>),
  ]);

  const extraction = {
    total_passages: meta.passages,
    total_entities: meta.entities_extracted,
    total_triples: meta.triples,
    triples_per_passage_mean: parseFloat((meta.triples / meta.passages).toFixed(1)),
    predicate_distribution: meta.predicate_distribution,
    entity_type_distribution: {},
  };

  const linking = {
    link_rate: meta.link_rate,
    linked_to_snomed: meta.entities_linked,
    mean_match_score: 0,
    total_entities: meta.entities_extracted,
    total_linked_triples: 0,
    triples_with_both_linked: 0,
    unlinked_entities: [],
  };

  const docGraph = {
    doc_graph: { nodes: meta.graph_nodes, edges: meta.graph_edges, document_edges: meta.graph_edges, weakly_connected_components: 0 },
    merged_graph: { nodes: meta.graph_nodes, edges: meta.graph_edges + meta.snomed_edges, document_edges: meta.graph_edges, snomed_edges: meta.snomed_edges },
  };

  return { triples, chains, chainDetails, chainStats, extraction, linking, docGraph, meta };
}

async function loadPipelineData(id: DatasetId): Promise<PipelineData> {
  if (id === "synthetic") return loadSynthetic();
  return loadRealDataset(id as Exclude<DatasetId, "synthetic">);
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
  const [dataset, setDataset] = useState<DatasetId>("synthetic");
  const [data, setData] = useState<PipelineData | null>(null);
  const [logicData, setLogicData] = useState<LogicGraphData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<TabId>("chains");
  const theme = useTheme();
  const isMobile = useMediaQuery(theme.breakpoints.down("sm"));

  useEffect(() => {
    setData(null);
    setLogicData(null);
    setError(null);
    loadPipelineData(dataset).then(setData).catch((e) => setError(e.message));
    loadLogicData(dataset).then(setLogicData).catch(() => setLogicData(null));
  }, [dataset]);

  return (
    <Box sx={{ bgcolor: "background.default", minHeight: "100vh" }}>
      {/* ── Header ──────────────────────────────────────────────────── */}
      <Box
        sx={{
          borderBottom: `1px solid ${theme.rheo.border}`,
          bgcolor: "background.paper",
          px: { xs: 2, sm: 3, md: 5 },
        }}
      >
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
                GM-VAE · Document Knowledge Graph · Constrained Reasoning Chains
              </Typography>
            )}
          </Box>
          <ThemeSwitcher />
        </Box>

        <Tabs
          value={activeTab}
          onChange={(_, v: TabId) => setActiveTab(v)}
          sx={{
            minHeight: 0,
            "& .MuiTab-root": {
              minHeight: { xs: 44, sm: 52 },
              fontSize: { xs: 11, sm: 13 },
              fontWeight: 500,
              textTransform: "none",
              letterSpacing: 0,
              px: { xs: 1.5, sm: 2 },
            },
          }}
        >
          <Tab value="chains"      label="Reasoning Chains" icon={<AccountTreeIcon sx={{ fontSize: 15 }} />} iconPosition="start" />
          <Tab value="logic"       label="Document Logic"   icon={<SchemaIcon sx={{ fontSize: 15 }} />}      iconPosition="start" />
          <Tab value="triples"     label="Triples"          icon={<TableChartIcon sx={{ fontSize: 15 }} />}  iconPosition="start" />
          <Tab value="constraints" label="Constraints"      icon={<VerifiedIcon sx={{ fontSize: 15 }} />}    iconPosition="start" />
          <Tab value="coverage"    label="Coverage Gap"     icon={<BarChartIcon sx={{ fontSize: 15 }} />}    iconPosition="start" />
          <Tab value="graph3d"     label="3D Graph"         icon={<ScatterPlotIcon sx={{ fontSize: 15 }} />} iconPosition="start" />
        </Tabs>
      </Box>

      {/* ── Dataset selector ────────────────────────────────────────── */}
      <Box
        sx={{
          bgcolor: "background.paper",
          borderBottom: `1px solid ${theme.rheo.border}`,
          px: { xs: 2, sm: 3, md: 5 },
          py: 1,
          display: "flex",
          alignItems: "center",
          gap: 1.5,
          flexWrap: "wrap",
        }}
      >
        <ArticleIcon sx={{ fontSize: 14, color: "text.secondary" }} />
        <Typography variant="caption" color="text.secondary" sx={{ fontWeight: 600, fontSize: 11 }}>
          Document source:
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
                        fontWeight: 700,
                        px: 0.5,
                        py: 0.1,
                        borderRadius: 0.5,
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
                height: 26,
                bgcolor: active ? theme.rheo.grounded.main : "transparent",
                color: active ? "#fff" : "text.secondary",
                border: `1px solid ${active ? theme.rheo.grounded.main : theme.rheo.border}`,
                cursor: "pointer",
                fontWeight: active ? 600 : 400,
                "& .MuiChip-label": { px: 1 },
              }}
            />
            </Tooltip>
          );
        })}

        {/* Article citation + source link */}
        {data?.meta && (
          <Box sx={{ ml: "auto", display: "flex", alignItems: "center", gap: 1 }}>
            <Typography variant="caption" color="text.secondary" sx={{ fontSize: 10, fontStyle: "italic" }}>
              {data.meta.pmcid} · {data.meta.license}
            </Typography>
            {data.meta.source_url && (
              <Typography
                component="a"
                href={data.meta.source_url}
                target="_blank"
                rel="noopener noreferrer"
                variant="caption"
                sx={{ fontSize: 10, color: theme.rheo.features.main, textDecoration: "none", "&:hover": { textDecoration: "underline" } }}
              >
                View article ↗
              </Typography>
            )}
          </Box>
        )}
      </Box>

      {/* ── Content ─────────────────────────────────────────────────── */}
      <Container maxWidth="xl" sx={{ py: 4, px: { xs: 2, md: 4 } }}>
        {!data && !error && (
          <Box sx={{ display: "flex", justifyContent: "center", pt: 8 }}>
            <CircularProgress size={32} />
          </Box>
        )}

        {error && (
          <Box sx={{ p: 2, borderRadius: 2, border: `1px solid ${theme.rheo.ungrounded.main}40`, bgcolor: theme.rheo.ungrounded.light }}>
            <Typography variant="body2" color="error">{error}</Typography>
          </Box>
        )}

        {data && (
          <Box sx={{ display: "flex", flexDirection: "column", gap: 5 }}>

            {/* ── Stats row ──────────────────────────────────────────── */}
            <Box sx={{ display: "flex", gap: 2, flexWrap: "wrap" }}>
              <StatCard
                value={data.extraction.total_passages}
                label="Source passages"
                sub={data.meta?.subtitle ?? "Synthetic pneumonia guideline"}
                accent={theme.rheo.features.main}
              />
              <StatCard
                value={data.extraction.total_entities}
                label="Entities extracted"
                sub={`${(data.linking.link_rate * 100).toFixed(0)}% linked to SNOMED`}
              />
              <StatCard
                value={data.extraction.total_triples}
                label="Triples"
                sub={`${data.extraction.triples_per_passage_mean} per passage`}
              />
              <StatCard
                value={data.docGraph.merged_graph.nodes}
                label="Graph nodes"
                sub={`${data.docGraph.merged_graph.edges} edges · ${data.docGraph.merged_graph.snomed_edges} SNOMED bridges`}
              />
              <StatCard
                value={data.chainStats.total_chains}
                label="Reasoning chains"
                sub={`${(data.chainStats.mean_motif_coverage * 100).toFixed(0)}% mean motif coverage`}
                accent={theme.rheo.grounded.main}
              />
            </Box>

            <Divider sx={{ borderColor: "rgba(0,0,0,0.06)" }} />

            {/* ── CHAINS TAB ─────────────────────────────────────────── */}
            {activeTab === "chains" && (
              <Box>
                <SectionHeader
                  label="Reasoning Chains"
                  description={
                    data.chainDetails
                      ? "Chains from a real PMC article, evaluated by Gemini for factual accuracy and clinical coherence. Quality badges show step-level FA and chain-level coherence."
                      : "Causal paths from findings to diagnoses/treatments, decomposed into SNOMED motif patterns. Green = motif-matched, red = unmatched gap."
                  }
                />
                {data.chains.length === 0 ? (
                  <Box sx={{ p: 3, borderRadius: 2, border: `1px solid ${theme.rheo.border}`, bgcolor: "background.paper", textAlign: "center" }}>
                    <Typography variant="body2" color="text.secondary" gutterBottom>
                      No reasoning chains extracted from this document.
                    </Typography>
                    <Typography variant="caption" color="text.secondary">
                      The document graph is too sparse for connected paths — try the Triples or 3D Graph tabs to explore the raw extracted knowledge.
                    </Typography>
                  </Box>
                ) : (
                <Box sx={{ display: "flex", flexDirection: "column", gap: 2 }}>
                  {data.chains.map((chain, i) => (
                    <ChainFlow
                      key={i}
                      chain={chain}
                      index={i}
                      evalDetail={data.chainDetails?.[i]}
                    />
                  ))}
                </Box>
                )}

                {/* Legend */}
                <Box sx={{ mt: 3, display: "flex", gap: 2.5, flexWrap: "wrap" }}>
                  {[
                    { color: "#e15759", label: "disorder" },
                    { color: "#4e79a7", label: "finding" },
                    { color: "#59a14f", label: "body_structure" },
                    { color: "#f28e2b", label: "organism" },
                    { color: "#17becf", label: "substance" },
                    { color: "#9c755f", label: "procedure" },
                    { color: "#edc948", label: "morphologic_abnormality" },
                    { color: "#bab0ac", label: "qualifier_value" },
                  ].map(({ color, label }) => (
                    <Box key={label} sx={{ display: "flex", alignItems: "center", gap: 0.75 }}>
                      <Box sx={{ width: 10, height: 10, borderRadius: 2, bgcolor: color, opacity: 0.8 }} />
                      <Typography variant="caption" color="text.secondary" sx={{ fontSize: 10 }}>
                        {label}
                      </Typography>
                    </Box>
                  ))}
                </Box>
              </Box>
            )}

            {/* ── DOCUMENT LOGIC TAB ────────────────────────────────── */}
            {activeTab === "logic" && (
              <Box>
                <SectionHeader
                  label="Document Logic Graph"
                  description="A non-LLM layered reasoning view for the selected document. It connects sparse article sentences through rhetorical roles, shared anchors, adjacency, and attention-like bridge edges."
                />
                {logicData ? (
                  <DocumentLogicPanel data={logicData} />
                ) : (
                  <Box sx={{ p: 3, borderRadius: 2, border: `1px solid ${theme.rheo.border}`, bgcolor: "background.paper" }}>
                    <Typography variant="body2" color="text.secondary">
                      Document logic data is not available.
                    </Typography>
                  </Box>
                )}
              </Box>
            )}

            {/* ── TRIPLES TAB ────────────────────────────────────────── */}
            {activeTab === "triples" && (
              <Box>
                <SectionHeader
                  label="Document Triples"
                  description="All (subject, predicate, object) triples extracted via Gemini Flash. Colored dots show SNOMED link quality: green = high confidence (≥80), orange = borderline, grey = unlinked."
                />
                <TripleTable triples={data.triples} />
              </Box>
            )}

            {/* ── CONSTRAINTS TAB ────────────────────────────────────── */}
            {activeTab === "constraints" && (
              <Box>
                <SectionHeader
                  label="Constraint Validation"
                  description="Structural assumptions about the knowledge graph, evaluated against the real pipeline output. Each constraint is a falsifiable claim — a failure is a diagnostic signal, not a crash."
                />
                <ConstraintPanel triples={data.triples} chains={data.chains} />
                <Box sx={{ mt: 4 }}>
                  <SectionHeader label="What this means" description="These constraints are the type-system for the reasoning layer. When you connect an LLM to this graph, the LLM's token generation is validated against these rules at each forward pass — it can only follow derivation paths that the graph says are structurally sound. A violated constraint surfaces as a missing grounding path, not a silent hallucination." />
                </Box>
              </Box>
            )}

            {/* ── COVERAGE GAP TAB ───────────────────────────────────── */}
            {activeTab === "coverage" && (
              <Box>
                <SectionHeader
                  label="Predicate Coverage Gap"
                  description="Predicates in our extraction vocabulary vs. predicates covered by at least one SNOMED motif. Green = we have inference rules for this predicate type. Orange = gap."
                />
                <PredicateChart predicateDist={data.extraction.predicate_distribution} />

                <Box sx={{ mt: 4, p: 2.5, borderRadius: 2, border: `1px solid ${theme.rheo.border}`, bgcolor: "background.paper" }}>
                  <Typography variant="body2" fontWeight={600} gutterBottom>Why coverage matters</Typography>
                  <Typography variant="body2" color="text.secondary" sx={{ lineHeight: 1.7 }}>
                    Each predicate gap means there is no motif-grounded inference rule for that edge type. When the LLM tries to reason through a TREATS or INDICATES edge, the graph layer has no proof template to validate against — it either blocks the derivation or lets it pass without a grounded justification. Closing these gaps by adding knowledge sources (DrugBank, ICD, clinical literature) directly increases the fraction of LLM reasoning steps that can be formally verified.
                  </Typography>
                  <Box sx={{ mt: 2, display: "flex", gap: 2, flexWrap: "wrap" }}>
                    {[
                      { source: "DrugBank", closes: ["TREATS", "CONTRAINDICATES", "HAS_ACTIVE_INGREDIENT"] },
                      { source: "ICD-10 / NLP", closes: ["INDICATES", "DIAGNOSED_BY"] },
                      { source: "Clinical corpus", closes: ["RISK_FACTOR_FOR", "OCCURS_IN", "SEVERITY"] },
                    ].map(({ source, closes }) => (
                      <Box key={source} sx={{ p: 1.5, borderRadius: 1.5, border: `1px solid ${theme.rheo.border}`, minWidth: 180 }}>
                        <Typography variant="caption" fontWeight={700} display="block">{source}</Typography>
                        {closes.map((p) => (
                          <Typography key={p} variant="caption" sx={{ color: "#e8943a", fontFamily: "monospace", display: "block", fontSize: 10 }}>{p}</Typography>
                        ))}
                      </Box>
                    ))}
                  </Box>
                </Box>
              </Box>
            )}

            {/* ── 3D GRAPH TAB ───────────────────────────────────────── */}
            {activeTab === "graph3d" && (
              <Box>
                <SectionHeader
                  label="3D Knowledge Graph"
                  description="Force-directed 3D layout of all extracted entities and relationships. Bright nodes and animated edges mark the reasoning chains. Click connections in the side panel to focus the camera on them."
                />
                <Suspense fallback={<Box sx={{ display: "flex", justifyContent: "center", pt: 6 }}><CircularProgress size={28} /></Box>}>
                  <KnowledgeGraph3D triples={data.triples} chains={data.chains} />
                </Suspense>
              </Box>
            )}

          </Box>
        )}
      </Container>
    </Box>
  );
}
