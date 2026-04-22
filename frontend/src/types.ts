export interface SAEFeature {
  feature_id: string;
  model?: string;
  layer: number;
  index: number;
  label: string;
  label_source?: string;
  activation: number;
  position?: number | null;
  top_examples?: string[];
  neuronpedia_source_id?: string;
}

export interface Alignment {
  feature_id: string;
  kg_node_id: string | null;
  similarity: number;
  aligned: boolean;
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
  response_text: string;
  segments: Segment[];
  aggregate_grounding: number;
  model_used?: string;
  kg_nodes?: KGNode[];
  kg_edges?: KGEdge[];
}

export type GenerateResult = {
  prompt: string;
  response_text: string;
  model_used: string;
  traced_tokens: Array<{
    token: string | null;
    position: number | null;
    features: SAEFeature[];
  }>;
};
