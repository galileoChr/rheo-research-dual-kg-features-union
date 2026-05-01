"""Manual R-GCN motif encoder for tiny typed motif graphs."""

from __future__ import annotations

from typing import Any

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover - tests skip when torch is absent
    torch = None
    nn = None
    TORCH_IMPORT_ERROR = exc
else:
    TORCH_IMPORT_ERROR = None


class MotifEncoder(nn.Module if nn is not None else object):
    """Encode motif patterns into fixed-size vectors with basis-decomposed R-GCN layers."""

    def __init__(
        self,
        semantic_tags: list[str],
        edge_types: list[str],
        semantic_embed_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 3,
        n_bases: int = 30,
    ) -> None:
        if TORCH_IMPORT_ERROR is not None:
            raise TORCH_IMPORT_ERROR
        super().__init__()
        self.semantic_tags = sorted(set(semantic_tags) | {"unknown"})
        self.edge_types = sorted(set(edge_types) | {"UNKNOWN"})
        self.tag_to_idx = {tag: idx for idx, tag in enumerate(self.semantic_tags)}
        self.edge_to_idx = {edge: idx for idx, edge in enumerate(self.edge_types)}
        self.hidden_dim = hidden_dim
        self.n_bases = min(n_bases, max(1, len(self.edge_types)))

        self.node_embedding = nn.Embedding(len(self.semantic_tags), semantic_embed_dim)
        self.input_projection = nn.Linear(semantic_embed_dim, hidden_dim)
        self.self_loop = nn.ModuleList(nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers))
        self.bases = nn.ParameterList(
            torch.nn.Parameter(torch.empty(self.n_bases, hidden_dim, hidden_dim))
            for _ in range(num_layers)
        )
        self.coefficients = nn.ParameterList(
            torch.nn.Parameter(torch.empty(len(self.edge_types), self.n_bases))
            for _ in range(num_layers)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(hidden_dim) for _ in range(num_layers))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for basis in self.bases:
            nn.init.xavier_uniform_(basis)
        for coeff in self.coefficients:
            nn.init.xavier_uniform_(coeff)

    def _edge_weight(self, layer: int, edge_type: str):
        edge_idx = self.edge_to_idx.get(edge_type, self.edge_to_idx["UNKNOWN"])
        coeff = self.coefficients[layer][edge_idx]
        return torch.einsum("b,bij->ij", coeff, self.bases[layer])

    def encode_one(self, motif: dict[str, Any]):
        nodes = motif["pattern"]["nodes"]
        role_to_index = {node["role"]: idx for idx, node in enumerate(nodes)}
        tag_indices = torch.tensor(
            [self.tag_to_idx.get(node["semantic_tag"], self.tag_to_idx["unknown"]) for node in nodes],
            dtype=torch.long,
            device=self.node_embedding.weight.device,
        )
        h = self.input_projection(self.node_embedding(tag_indices))
        for layer_idx in range(len(self.self_loop)):
            messages = self.self_loop[layer_idx](h)
            counts = torch.ones((h.shape[0], 1), dtype=h.dtype, device=h.device)
            for edge in motif["pattern"]["edges"]:
                source_idx = role_to_index[edge["source"]]
                target_idx = role_to_index[edge["target"]]
                weight = self._edge_weight(layer_idx, edge["type"])
                messages[target_idx] = messages[target_idx] + h[source_idx] @ weight
                counts[target_idx] = counts[target_idx] + 1.0
            h = torch.relu(self.norms[layer_idx](messages / counts))
        return h.mean(dim=0)

    def forward(self, motifs: list[dict[str, Any]]):
        if not motifs:
            return torch.empty((0, self.hidden_dim), device=self.node_embedding.weight.device)
        return torch.stack([self.encode_one(motif) for motif in motifs], dim=0)


def vocabularies_from_motifs(motifs: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    semantic_tags = sorted({node["semantic_tag"] for motif in motifs for node in motif["pattern"]["nodes"]})
    edge_types = sorted({edge["type"] for motif in motifs for edge in motif["pattern"]["edges"]})
    return semantic_tags, edge_types
