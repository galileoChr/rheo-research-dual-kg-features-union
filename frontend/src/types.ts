export interface SAEFeature {
  feature_id: string;
  model?: string;
  layer: number;
  index: number;
  label: string;
  activation: number;
  position?: number | null;
  top_examples?: string[];
}

export interface Alignment {
  feature_id: string;
  kg_node_id: string | null;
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
  response_text: string;
  segments: Segment[];
  aggregate_grounding: number;
  model_used?: string;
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

