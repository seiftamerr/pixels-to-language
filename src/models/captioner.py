"""Task 2.2 models: frozen visual encoder -> latent grid -> autoregressive text decoder.

  image -> Encoder.forward_map -> (B, C, h, w) -> flatten -> (B, N=h*w, C)  "visual tokens"
        -> decoder (LSTM with attention | Transformer) -> next-word distribution, one word at a time.

Two decoders behind ONE interface (`CaptionDecoder`), so training, greedy/beam decoding, metrics
and the CLI are written once and the decoders are swapped from the config:
  * lstm_attention  Show, Attend and Tell (Xu et al., 2015): additive attention over the N regions
                    at every step, gated context, LSTM cell, doubly stochastic attention penalty.
  * transformer     Transformer decoder (Vaswani et al., 2017): masked self-attention over the words
                    so far + cross-attention over the N regions.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from src.models.base import Encoder
from src.models.loading import build_encoder_from_cfg, set_trainable

_DECODERS: dict[str, type] = {}


def register_decoder(name: str):
    def deco(cls):
        _DECODERS[name] = cls
        return cls
    return deco


class CaptionDecoder(nn.Module, ABC):
    """forward(): teacher forcing for training. init_state()/step(): one word at a time for inference."""

    @abstractmethod
    def forward(self, feats: torch.Tensor, tokens_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """feats (B,N,C), tokens_in (B,T) starting with <sos> -> (logits (B,T,V), auxiliary loss scalar)."""

    @abstractmethod
    def init_state(self, feats: torch.Tensor):
        """Pre-compute what every step needs (projected memory, initial hidden state)."""

    @abstractmethod
    def step(self, prefix: torch.Tensor, state) -> tuple[torch.Tensor, object, torch.Tensor | None]:
        """prefix (B,t) -> (logits for the next word (B,V), new state, attention over N regions or None)."""

    @staticmethod
    @abstractmethod
    def reorder_state(state, index: torch.Tensor):
        """Select rows of the state (beam search)."""


# ------------------------------------------------------------------ LSTM ---
class AdditiveAttention(nn.Module):
    def __init__(self, feat_dim: int, hidden: int, att_dim: int):
        super().__init__()
        self.enc = nn.Linear(feat_dim, att_dim)
        self.dec = nn.Linear(hidden, att_dim)
        self.v = nn.Linear(att_dim, 1)

    def forward(self, feats, feats_proj, h):
        e = self.v(torch.tanh(feats_proj + self.dec(h).unsqueeze(1))).squeeze(2)  # (B,N)
        alpha = e.softmax(1)
        return (alpha.unsqueeze(2) * feats).sum(1), alpha


@register_decoder("lstm_attention")
class LSTMAttentionDecoder(CaptionDecoder):
    def __init__(self, vocab_size: int, feat_dim: int, embed_dim: int = 256, hidden: int = 512, att_dim: int = 256,
                 dropout: float = 0.5, att_reg: float = 1.0, **_):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.att = AdditiveAttention(feat_dim, hidden, att_dim)
        self.init_h, self.init_c = nn.Linear(feat_dim, hidden), nn.Linear(feat_dim, hidden)
        self.gate = nn.Linear(hidden, feat_dim)
        self.cell = nn.LSTMCell(embed_dim + feat_dim, hidden)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, vocab_size)
        self.att_reg = att_reg

    def init_state(self, feats):
        mean = feats.mean(1)
        return {"feats": feats, "proj": self.att.enc(feats), "h": torch.tanh(self.init_h(mean)),
                "c": torch.tanh(self.init_c(mean))}

    def _one(self, word, st):
        ctx, alpha = self.att(st["feats"], st["proj"], st["h"])
        ctx = torch.sigmoid(self.gate(st["h"])) * ctx
        h, c = self.cell(torch.cat([self.embed(word), ctx], 1), (st["h"], st["c"]))
        return self.out(self.drop(h)), {**st, "h": h, "c": c}, alpha

    def forward(self, feats, tokens_in):
        st = self.init_state(feats)
        logits, alphas = [], []
        for t in range(tokens_in.size(1)):
            lg, st, a = self._one(tokens_in[:, t], st)
            logits.append(lg)
            alphas.append(a)
        alphas = torch.stack(alphas, 1)  # (B,T,N)
        # doubly stochastic regularisation: every region should be attended ~once over the sentence
        aux = self.att_reg * ((1.0 - alphas.sum(1)) ** 2).mean()
        return torch.stack(logits, 1), aux

    def step(self, prefix, state):
        return self._one(prefix[:, -1], state)

    @staticmethod
    def reorder_state(state, index):
        return {k: v.index_select(0, index) for k, v in state.items()}


# ----------------------------------------------------------- Transformer ---
class SinusoidalPositions(nn.Module):
    def __init__(self, dim: int, max_len: int = 512):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
        pe = torch.zeros(max_len, dim)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x):
        return x + self.pe[: x.size(1)].unsqueeze(0)


@register_decoder("transformer")
class TransformerCaptionDecoder(CaptionDecoder):
    def __init__(self, vocab_size: int, feat_dim: int, d_model: int = 512, n_heads: int = 8, n_layers: int = 3,
                 ff_dim: int = 2048, dropout: float = 0.1, max_regions: int = 256, pad_id: int = 0, **_):
        super().__init__()
        self.mem_proj = nn.Sequential(nn.Linear(feat_dim, d_model), nn.LayerNorm(d_model))
        self.region_pos = nn.Parameter(torch.zeros(1, max_regions, d_model))  # learned 2-D position, flattened
        nn.init.trunc_normal_(self.region_pos, std=0.02)
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos = SinusoidalPositions(d_model)
        layer = nn.TransformerDecoderLayer(d_model, n_heads, ff_dim, dropout, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, vocab_size)
        self.drop = nn.Dropout(dropout)
        self.d_model, self.pad_id = d_model, pad_id

    def _memory(self, feats):
        return self.drop(self.mem_proj(feats) + self.region_pos[:, : feats.size(1)])

    def _decode(self, memory, tokens):
        t = tokens.size(1)
        causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=tokens.device), diagonal=1)
        x = self.drop(self.pos(self.embed(tokens) * math.sqrt(self.d_model)))
        y = self.decoder(x, memory, tgt_mask=causal, tgt_key_padding_mask=tokens.eq(self.pad_id),
                         tgt_is_causal=True)
        return self.out(self.norm(y))

    def forward(self, feats, tokens_in):
        return self._decode(self._memory(feats), tokens_in), feats.new_zeros(())

    def init_state(self, feats):
        return {"memory": self._memory(feats)}

    def step(self, prefix, state):
        # re-runs the prefix (no KV cache): simple and fast enough for <= 30 words
        return self._decode(state["memory"], prefix)[:, -1], state, None

    @staticmethod
    def reorder_state(state, index):
        return {"memory": state["memory"].index_select(0, index)}


# --------------------------------------------------------------- wrapper ---
class Captioner(nn.Module):
    def __init__(self, encoder: Encoder, decoder: CaptionDecoder, freeze_encoder: bool = True):
        super().__init__()
        self.encoder, self.decoder = encoder, decoder
        self.freeze_encoder = freeze_encoder
        set_trainable(self.encoder, not freeze_encoder)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """(B,3,H,W) -> visual tokens (B, N, C)."""
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_encoder):
            fmap = self.encoder.forward_map(images)
        return fmap.flatten(2).transpose(1, 2).float()

    def forward(self, images, tokens_in, repeat: int = 1):
        feats = self.encode(images)
        if repeat > 1:  # k captions per image share one encoder pass
            feats = feats.repeat_interleave(repeat, 0)
        return self.decoder(feats, tokens_in)

    def decoder_parameters(self):
        return list(self.decoder.parameters())

    # ------------------------------------------------------------ decoding
    @torch.no_grad()
    def greedy(self, images, sos: int, eos: int, max_len: int = 30, return_attention: bool = False):
        st = self.decoder.init_state(self.encode(images))
        b = images.size(0)
        seq = torch.full((b, 1), sos, dtype=torch.long, device=images.device)
        done = torch.zeros(b, dtype=torch.bool, device=images.device)
        atts = []
        for _ in range(max_len + 1):
            logits, st, att = self.decoder.step(seq, st)
            nxt = logits.argmax(-1).masked_fill(done, eos)
            seq = torch.cat([seq, nxt.unsqueeze(1)], 1)
            if att is not None:
                atts.append(att)
            done |= nxt.eq(eos)
            if done.all():
                break
        att = torch.stack(atts, 1) if (return_attention and atts) else None
        return (seq[:, 1:], att) if return_attention else seq[:, 1:]

    @torch.no_grad()
    def beam_search(self, images, sos: int, eos: int, beam: int = 3, max_len: int = 30, alpha: float = 0.7):
        """Batched beam search with length normalisation score / len**alpha."""
        if beam <= 1:
            return self.greedy(images, sos, eos, max_len)
        b, dev = images.size(0), images.device
        feats = self.encode(images).repeat_interleave(beam, 0)          # (B*k, N, C)
        st = self.decoder.init_state(feats)
        seq = torch.full((b * beam, 1), sos, dtype=torch.long, device=dev)
        scores = torch.zeros(b, beam, device=dev)
        scores[:, 1:] = float("-inf")                                    # all beams start identical
        done = torch.zeros(b * beam, dtype=torch.bool, device=dev)
        lengths = torch.zeros(b * beam, device=dev)
        for _ in range(max_len + 1):
            logits, st, _ = self.decoder.step(seq, st)
            logp = logits.float().log_softmax(-1)                        # (B*k, V)
            v = logp.size(-1)
            # finished beams may only continue with <eos> at zero cost
            logp[done] = float("-inf")
            logp[done, eos] = 0.0
            cand = (scores.view(-1, 1) + logp).view(b, beam * v)
            new_len = (lengths + (~done).float()).view(b, beam, 1).expand(b, beam, v).reshape(b, beam * v)
            norm = cand / new_len.clamp(min=1).pow(alpha)
            top = norm.topk(beam, dim=1).indices                         # (B, k)
            beam_idx, word = top // v, top % v
            flat = (beam_idx + torch.arange(b, device=dev).unsqueeze(1) * beam).view(-1)
            scores = cand.gather(1, top)
            seq = torch.cat([seq.index_select(0, flat), word.view(-1, 1)], 1)
            st = self.decoder.reorder_state(st, flat)
            lengths = new_len.gather(1, top).view(-1)
            done = done.index_select(0, flat) | word.view(-1).eq(eos)
            if done.all():
                break
        best = (scores / lengths.view(b, beam).clamp(min=1).pow(alpha)).argmax(1)
        pick = best + torch.arange(b, device=dev) * beam
        return seq.index_select(0, pick)[:, 1:]


def build_captioner(model_cfg: dict, vocab_size: int, pad_id: int = 0) -> tuple[Captioner, dict]:
    encoder, info = build_encoder_from_cfg(model_cfg)
    name = model_cfg.get("decoder", "lstm_attention")
    if name not in _DECODERS:
        raise KeyError(f"Unknown decoder {name!r}. Available: {sorted(_DECODERS)}")
    dec = _DECODERS[name](vocab_size=vocab_size, feat_dim=encoder.out_dim, pad_id=pad_id,
                          **(model_cfg.get("decoder_args") or {}))
    return Captioner(encoder, dec, freeze_encoder=bool(model_cfg.get("freeze_encoder", True))), info
