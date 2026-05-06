// ── GM-VAE Document Graph types ───────────────────────────────────────────────

export type DatasetId =
  | "synthetic"
  | "hatton"
  | "antoon"
  | "levy2008_sepsis_guidelines"
  | "weiss2020_pediatric_sepsis"
  | "reddy2024_hfpef"
  | "kalantar2023_ckd"
  | "pastori2022_afib"
  | "saha2025_cardiovascular";

export interface DatasetMeta {
  id: DatasetId;
  title: string;
  subtitle: string;
  pmcid?: string;
  license?: string;
  source_url?: string;
  passages: number;
  triples: number;
  entities_extracted: number;
  entities_linked: number;
  link_rate: number;
  graph_nodes: number;
  graph_edges: number;
  snomed_edges: number;
  predicate_distribution: Record<string, number>;
}

export interface LinkedTriple {
  subject: string;
  subject_type: string;
  subject_sctid: string | null;
  subject_snomed_term: string | null;
  subject_match_score: number;
  predicate: string;
  object: string;
  object_type: string;
  object_sctid: string | null;
  object_snomed_term: string | null;
  object_match_score: number;
  evidence: string;
  passage_id: string;
  section: string;
}

export interface ChainEdge {
  source: string;
  source_term: string;
  source_tag: string;
  rel_type: string;
  target: string;
  target_term: string;
  target_tag: string;
  evidence: string;
  passage_id: string;
  source_db: string;
}

export interface MatchedMotif {
  motif_id: string;
  edge_indices: number[];
  size: number;
}

export interface ReasoningChain {
  chain: string[];
  node_ids: string[];
  edges: ChainEdge[];
  matched_motifs: MatchedMotif[];
  unmatched_edges: Array<{ edge_index: number; pattern: string }>;
  motif_coverage: number;
  chain_length: number;
  provenance_completeness: number;
}

export interface ChainEvalDetail {
  chain: string[];
  chain_length: number;
  constraint_passed: boolean;
  constraint_violations: string[];
  evaluation: {
    clinical_coherence: boolean;
    coherence_explanation: string;
    factual_accuracy: boolean[];
    factual_accuracy_rate: number;
    missing_steps: string[];
  };
  motif_coverage: number;
  provenance_completeness: number;
  quality_score: number;
  snomed_distance: number | null;
  snomed_within_3_hops: boolean;
}

export interface ExtractionStats {
  total_passages: number;
  total_entities: number;
  total_triples: number;
  triples_per_passage_mean: number;
  predicate_distribution: Record<string, number>;
  entity_type_distribution: Record<string, number>;
}

export interface LinkingStats {
  link_rate: number;
  linked_to_snomed: number;
  mean_match_score: number;
  total_entities: number;
  total_linked_triples: number;
  triples_with_both_linked: number;
  unlinked_entities: string[];
}

export interface ChainStats {
  total_chains: number;
  mean_motif_coverage: number;
  fully_covered_chains: number;
  chains_above_0_7_coverage?: number;
  mean_chain_length: number;
  unique_motifs_used: number;
  unmatched_edge_types: Record<string, number>;
}

export interface DocGraphStats {
  doc_graph: { nodes: number; edges: number; document_edges: number; weakly_connected_components: number };
  merged_graph: { nodes: number; edges: number; document_edges: number; snomed_edges: number; weakly_connected_components?: number };
}

export interface PipelineData {
  triples: LinkedTriple[];
  chains: ReasoningChain[];
  chainDetails?: ChainEvalDetail[];
  extraction: ExtractionStats;
  linking: LinkingStats;
  chainStats: ChainStats;
  docGraph: DocGraphStats;
  meta?: DatasetMeta;
}

// ── Logic-from-text document graph types ─────────────────────────────────────

export interface LogicFrame {
  frame_id?: string;
  id?: string;
  role: string;
  section: string;
  text: string;
  anchors?: string[];
  numbers?: string[];
}

export interface LogicEdge {
  source: string;
  target: string;
  type: string;
  reason: string;
  weight: number;
}

export interface LogicChain {
  chain_id: string;
  chain_type: string;
  length: number;
  score?: number;
  roles: string[];
  frames: LogicFrame[];
  edges: LogicEdge[];
}

export interface LogicGraph {
  nodes: LogicFrame[];
  edges: LogicEdge[];
}

export interface LogicSummary {
  frames: number;
  edges: number;
  chains: number;
  roles: Record<string, number>;
  edge_types: Record<string, number>;
  chain_types: Record<string, number>;
  top_chains: LogicChain[];
}

export interface LogicGraphData {
  summary: LogicSummary;
  chains: LogicChain[];
  graph?: LogicGraph;
}
