"""GM-VAE model definition for motif assembly sequences."""

from __future__ import annotations

from typing import Any

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover
    torch = None
    nn = None
    TORCH_IMPORT_ERROR = exc
else:
    TORCH_IMPORT_ERROR = None


class GMVAE(nn.Module if nn is not None else object):
    def __init__(
        self,
        num_motifs: int,
        num_edge_types: int,
        max_anchor_positions: int = 30,
        motif_embed_dim: int = 256,
        anchor_embed_dim: int = 128,
        edge_type_embed_dim: int = 64,
        latent_dim: int = 128,
        transformer_layers: int = 4,
        transformer_heads: int = 8,
        feedforward_dim: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        if TORCH_IMPORT_ERROR is not None:
            raise TORCH_IMPORT_ERROR
        super().__init__()
        self.num_motifs = num_motifs
        self.stop_index = num_motifs
        self.d_model = motif_embed_dim + anchor_embed_dim + edge_type_embed_dim
        self.latent_dim = latent_dim

        self.motif_embedding = nn.Embedding(num_motifs + 1, motif_embed_dim)
        self.anchor_embedding = nn.Embedding(max_anchor_positions + 1, anchor_embed_dim)
        self.edge_type_embedding = nn.Embedding(max(1, num_edge_types), edge_type_embed_dim)
        self.position_embedding = nn.Embedding(max_anchor_positions + 1, self.d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=transformer_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)
        self.mu = nn.Linear(self.d_model, latent_dim)
        self.log_var = nn.Linear(self.d_model, latent_dim)

        self.latent_to_model = nn.Linear(latent_dim, self.d_model)
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=transformer_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            batch_first=True,
        )
        self.decoder = nn.TransformerEncoder(decoder_layer, num_layers=transformer_layers)
        self.motif_head = nn.Linear(self.d_model, num_motifs + 1)
        self.anchor_head = nn.Linear(self.d_model, max_anchor_positions + 1)

    def operation_embedding(self, motif_ids, anchor_ids, edge_type_ids, motif_vectors=None):
        if motif_vectors is None:
            motif_part = self.motif_embedding(motif_ids)
        else:
            motif_part = motif_vectors[motif_ids.clamp_max(motif_vectors.shape[0] - 1)]
        return torch.cat(
            [
                motif_part,
                self.anchor_embedding(anchor_ids),
                self.edge_type_embedding(edge_type_ids),
            ],
            dim=-1,
        )

    def encode(self, motif_ids, anchor_ids, edge_type_ids, padding_mask=None, motif_vectors=None):
        x = self.operation_embedding(motif_ids, anchor_ids, edge_type_ids, motif_vectors)
        positions = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
        x = x + self.position_embedding(positions)
        encoded = self.encoder(x, src_key_padding_mask=padding_mask)
        if padding_mask is not None:
            valid = (~padding_mask).unsqueeze(-1)
            pooled = (encoded * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
        else:
            pooled = encoded.mean(dim=1)
        return self.mu(pooled), self.log_var(pooled)

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode(self, z, decoder_inputs):
        batch_size, seq_len = decoder_inputs.shape
        base = self.latent_to_model(z).unsqueeze(1).expand(batch_size, seq_len, self.d_model)
        positions = torch.arange(seq_len, device=z.device).unsqueeze(0)
        x = base + self.position_embedding(positions)
        mask = torch.triu(torch.ones(seq_len, seq_len, device=z.device), diagonal=1).bool()
        decoded = self.decoder(x, mask=mask)
        return {
            "motif_logits": self.motif_head(decoded),
            "anchor_logits": self.anchor_head(decoded),
        }

    def forward(self, motif_ids, anchor_ids, edge_type_ids, padding_mask=None, motif_vectors=None):
        mu, log_var = self.encode(motif_ids, anchor_ids, edge_type_ids, padding_mask, motif_vectors)
        z = self.reparameterize(mu, log_var)
        outputs = self.decode(z, motif_ids)
        outputs.update({"mu": mu, "log_var": log_var, "z": z})
        return outputs


def beta_for_epoch(epoch: int, beta_start: float, beta_end: float, warmup_epochs: int) -> float:
    if warmup_epochs <= 0:
        return beta_end
    progress = min(1.0, max(0.0, epoch / warmup_epochs))
    return beta_start + (beta_end - beta_start) * progress


def kl_divergence(mu, log_var):
    return -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())
