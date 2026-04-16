export interface QueryRequest {
  prompt: string;
  model: "gemma-2-2b" | "mock";
  threshold: number;
  top_k: number;
}

export interface SAEFeature {
  feature_id: string;
  model: string;
  layer: number;
  index: number;
  label: string;
  activation: number;
  top_examples?: string[] | null;
}

export interface KGNode {
  id: string;
  label: string;
  type: string;
  ontology_code?: string | null;
  description: string;
}

export interface KGEdge {
  source: string;
  target: string;
  relation: string;
}

export interface KGSubgraph {
  nodes: KGNode[];
  edges: KGEdge[];
}

export interface Alignment {
  feature_id: string;
  kg_node_id?: string | null;
  similarity: number;
  aligned: boolean;
}

export interface Segment {
  id: number;
  text: string;
  label: string;
  anchor_tokens: string[];
  features: SAEFeature[];
  alignments: Alignment[];
  grounding_score: number;
  grounding_entropy: number;
  kg_path: string[];
  interpretation: string;
}

export interface PipelineResult {
  prompt: string;
  response: string;
  segments: Segment[];
  aggregate_grounding: number;
  noise_features: SAEFeature[];
  methodology_version: string;
}
