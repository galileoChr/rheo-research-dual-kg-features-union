export type GraphGroup = "domain" | "llm" | "union" | "noise";

export interface SAEFeature {
  model: string;
  layer: number;
  index: number;
  label: string;
  activation_score: number;
  top_activating_examples: string[];
  feature_id: string;
}

export interface Alignment {
  feature_id: string;
  kg_node_id: string;
  similarity_score: number;
  aligned: boolean;
}

export interface KGNode {
  id: string;
  label: string;
  type: string;
  ontology_code?: string | null;
  description?: string | null;
}

export interface KGEdge {
  source: string;
  target: string;
  relation: string;
}

export interface DomainSubgraph {
  nodes: KGNode[];
  edges: KGEdge[];
}

export interface PipelineResult {
  query: string;
  features: SAEFeature[];
  alignments: Alignment[];
  coherence_score: number;
  grounded_path: string[];
  noise_features: SAEFeature[];
  domain_subgraph: DomainSubgraph;
}

export interface GraphNode {
  id: string;
  label: string;
  group: GraphGroup;
  size: number;
  meta?: Record<string, string | number | undefined | null>;
}

export interface GraphLink {
  source: string;
  target: string;
  kind: "domain" | "llm" | "alignment";
}
