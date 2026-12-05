r"""The full encoder-decoder model (paper Figure 1, assembled).

This module does no new mathematics. Everything it contains is wiring, and the wiring
is where from-scratch reproductions go wrong -- not in the algebra of attention, which
is short enough to check by eye, but in which mask reaches which attention call, which
tensor is shifted by one position, and which matrices are shared.

===============================================================================
1. The data path
===============================================================================

    src ids (B, L_src)
      -> TokenEmbedding   * sqrt(d_model)          (sec. 3.4)
      -> + positional encoding, then dropout       (sec. 3.5, 5.4)
      -> Encoder stack, with the SOURCE padding mask
      => memory (B, L_src, d_model)

    tgt ids (B, L_tgt)
      -> TokenEmbedding   * sqrt(d_model)
      -> + positional encoding, then dropout
      -> Decoder stack, with
             self-attention  : target padding AND causal mask
             cross-attention : the SOURCE padding mask, over memory
      -> TiedOutputProjection
      => logits (B, L_tgt, vocab_size)

The encoder runs ONCE per batch. Every decoder layer attends over the same memory.

===============================================================================
2. The shift, and what this module does not do
===============================================================================

Training is teacher-forced: the decoder is fed the target sequence shifted right by
one (prefixed with BOS) and asked to predict the unshifted target. That shift is a
property of the DATA, not of the model, so it lives in the batching code (M5) and not
here. This module's contract is narrow and worth stating precisely, because the
alternative -- a model that silently shifts its own input -- produces a loss that
looks healthy while measuring the wrong thing:

    forward(src, tgt_input) returns logits aligned with tgt_input, position for
    position. logits[:, i] predicts the token that FOLLOWS tgt_input[:, i].

``test_logits_are_aligned_with_the_decoder_input`` holds this contract in place.

===============================================================================
3. Parameter count against the published 65M
===============================================================================

The paper's Table 3 reports 65 x 10^6 parameters for the base model. The exact count
for the architecture as specified -- 37000 shared vocabulary, d_model 512, N = 6,
d_ff 2048, three-way tied embeddings, post-norm -- is

    tied embedding      37000 * 512                             = 18,944,000
    per encoder layer   4*(512^2) + 4*512                       =  1,050,624   attention
                        2*512*2048 + 2048 + 512                 =  2,099,712   feed-forward
                        2 * 2*512                               =      2,048   2 LayerNorms
                                                                  -----------
                                                                   3,152,384   x 6 = 18,914,304
    per decoder layer   2 * 1,050,624                           =  2,101,248   2 attentions
                        2,099,712                                              feed-forward
                        3 * 2*512                               =      3,072   3 LayerNorms
                                                                  -----------
                                                                   4,204,032   x 6 = 25,224,192
                                                                  ===========
    total                                                          63,082,496

That is 63.1M, about 3% below the published figure, and the gap does not close under
any reading of the paper this project could find: the sinusoidal encoding is
parameter-free, the biases are already counted, and untying any of the three
embedding uses would overshoot by 18.9M rather than land on 65M. The paper states
the figure to two significant figures, and 63.1M does not round to 65M, so the
residual is unexplained rather than resolved. It is logged as a finding in
``docs/deviations.md`` rather than papered over by loosening a test.

The tests therefore assert two different things:

    - the count matches the closed form above EXACTLY, which is a real check on the
      architecture (a missing LayerNorm, an untied embedding, a shared layer, a
      dropped bias all fail it), and
    - the count is within 5% of the published 65M, which is a weaker claim, stated as
      such, and documents the discrepancy instead of hiding it.
"""

import torch
from torch import nn

from transformer.model.decoder import Decoder
from transformer.model.encoder import Encoder
from transformer.modules.embeddings import TiedOutputProjection, TokenEmbedding
from transformer.modules.masking import decoder_self_attention_mask, padding_mask
from transformer.modules.positional import (
    LearnedPositionalEncoding,
    SinusoidalPositionalEncoding,
)
from transformer.utils.config import Config, ModelConfig

__all__ = ["Transformer"]


class Transformer(nn.Module):
    r"""Encoder-decoder Transformer.

    Args:
        vocab_size: Shared source/target vocabulary size. The paper uses one joint
            BPE vocabulary (sec. 5.1), which is what makes three-way tying legal.
        d_model: Model width.
        n_heads: Attention heads.
        n_encoder_layers: Encoder depth.
        n_decoder_layers: Decoder depth.
        d_ff: Feed-forward inner width.
        max_seq_len: Largest position the positional encoding tabulates.
        dropout: Dropout on sublayer outputs, the embedding sum, and inside the FFN.
        attention_dropout: Dropout on attention weight matrices.
        norm_position: ``"post"`` (published) or ``"pre"`` (deviation D6).
        pos_encoding: ``"sinusoidal"`` (published) or ``"learned"`` (Table 3 row E).
        share_embeddings: Tie source embedding, target embedding and the pre-softmax
            projection (sec. 3.4).
        bias: Whether attention and feed-forward projections carry biases.
        pad_id: Padding token id, used to build masks in ``forward``. Defaults to 0;
            the tokenizer becomes the authority on this in M5.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        n_heads: int = 8,
        n_encoder_layers: int = 6,
        n_decoder_layers: int = 6,
        d_ff: int = 2048,
        max_seq_len: int = 512,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        norm_position: str = "post",
        pos_encoding: str = "sinusoidal",
        share_embeddings: bool = True,
        bias: bool = True,
        pad_id: int = 0,
    ) -> None:
        super().__init__()

        if pos_encoding not in ("sinusoidal", "learned"):
            raise ValueError(
                f"pos_encoding must be 'sinusoidal' or 'learned', got {pos_encoding!r}"
            )

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.max_seq_len = max_seq_len
        self.pad_id = pad_id
        self.share_embeddings = share_embeddings
        self.norm_position = norm_position

        # --- Embeddings (sec. 3.4) ------------------------------------------
        self.src_embedding = TokenEmbedding(vocab_size, d_model, padding_idx=pad_id)
        # When sharing, the target embedding IS the source embedding -- the same
        # module object, so there is one matrix and one .grad.
        self.tgt_embedding = (
            self.src_embedding
            if share_embeddings
            else TokenEmbedding(vocab_size, d_model, padding_idx=pad_id)
        )

        # --- Positional encoding (sec. 3.5) ---------------------------------
        # Separate instances for the two stacks: the sinusoidal table carries no
        # parameters so this costs nothing, and the learned variant is deliberately
        # not shared between source and target.
        encoding_type = (
            SinusoidalPositionalEncoding
            if pos_encoding == "sinusoidal"
            else LearnedPositionalEncoding
        )
        self.src_positional = encoding_type(d_model, max_seq_len, dropout)
        self.tgt_positional = encoding_type(d_model, max_seq_len, dropout)

        # --- Stacks (sec. 3.1) ----------------------------------------------
        self.encoder = Encoder(
            n_encoder_layers,
            d_model,
            n_heads,
            d_ff,
            dropout=dropout,
            attention_dropout=attention_dropout,
            norm_position=norm_position,
            bias=bias,
        )
        self.decoder = Decoder(
            n_decoder_layers,
            d_model,
            n_heads,
            d_ff,
            dropout=dropout,
            attention_dropout=attention_dropout,
            norm_position=norm_position,
            bias=bias,
        )

        # --- Output projection (sec. 3.4) -----------------------------------
        self.output_projection = TiedOutputProjection(
            d_model,
            vocab_size=vocab_size,
            weight=self.tgt_embedding.weight if share_embeddings else None,
        )

    # --- Construction from config -------------------------------------------

    @classmethod
    def from_model_config(cls, config: ModelConfig, pad_id: int = 0) -> "Transformer":
        """Build from a ``ModelConfig``, so an experiment is (git SHA, config file)."""
        return cls(
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            n_heads=config.n_heads,
            n_encoder_layers=config.n_encoder_layers,
            n_decoder_layers=config.n_decoder_layers,
            d_ff=config.d_ff,
            max_seq_len=config.max_seq_len,
            dropout=config.dropout,
            attention_dropout=config.attention_dropout,
            norm_position=config.norm_position,
            pos_encoding=config.pos_encoding,
            share_embeddings=config.share_embeddings,
            bias=config.bias,
            pad_id=pad_id,
        )

    @classmethod
    def from_config(cls, config: Config, pad_id: int = 0) -> "Transformer":
        """Build from a full ``Config``."""
        return cls.from_model_config(config.model, pad_id=pad_id)

    # --- Forward ------------------------------------------------------------

    def encode(
        self,
        src: torch.Tensor,
        src_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Embed and encode the source.

        Separated from ``forward`` because inference (M7) encodes once and then runs
        the decoder repeatedly against the same memory.

        Args:
            src: ``(B, L_src)`` source token ids.
            src_mask: Source key-padding mask, ``(B, 1, 1, L_src)``. Built from
                ``pad_id`` when omitted.

        Returns:
            ``(B, L_src, d_model)`` memory.
        """
        if src_mask is None:
            src_mask = padding_mask(src, self.pad_id)
        x = self.src_positional(self.src_embedding(src))
        return self.encoder(x, src_mask)

    def decode(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: torch.Tensor | None = None,
        memory_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Embed and decode the target against encoder memory.

        Args:
            tgt: ``(B, L_tgt)`` decoder input ids (already shifted; see module
                docstring section 2).
            memory: ``(B, L_src, d_model)`` encoder output.
            tgt_mask: Target padding-and-causal mask, ``(B, 1, L_tgt, L_tgt)``. Built
                from ``pad_id`` when omitted.
            memory_mask: Source padding mask for cross-attention.

        Returns:
            ``(B, L_tgt, d_model)`` decoder hidden states, before the projection.
        """
        if tgt_mask is None:
            tgt_mask = decoder_self_attention_mask(tgt, self.pad_id)
        y = self.tgt_positional(self.tgt_embedding(tgt))
        return self.decoder(y, memory, tgt_mask, memory_mask)

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        tgt_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the full model.

        Args:
            src: ``(B, L_src)`` source token ids.
            tgt: ``(B, L_tgt)`` decoder input ids.
            src_mask: Source key-padding mask; built from ``pad_id`` when omitted.
                Also used as the cross-attention mask.
            tgt_mask: Target padding-and-causal mask; built when omitted.

        Returns:
            ``(B, L_tgt, vocab_size)`` raw logits, aligned position-for-position with
            ``tgt``.
        """
        if src.dim() != 2 or tgt.dim() != 2:
            raise ValueError(
                f"expected 2-D (B, L) token ids, got src {tuple(src.shape)} and "
                f"tgt {tuple(tgt.shape)}"
            )
        if src.shape[0] != tgt.shape[0]:
            raise ValueError(
                f"batch size mismatch: src has {src.shape[0]}, tgt has {tgt.shape[0]}"
            )

        if src_mask is None:
            src_mask = padding_mask(src, self.pad_id)

        memory = self.encode(src, src_mask)
        # The cross-attention mask is the SOURCE mask: its keys are source
        # positions. See decoder.py docstring section 1.
        hidden = self.decode(tgt, memory, tgt_mask, memory_mask=src_mask)
        return self.output_projection(hidden)

    # --- Introspection ------------------------------------------------------

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Total parameter count, counting a shared matrix once.

        ``nn.Module.parameters()`` deduplicates by object identity, which is what
        makes three-way tying show up as one matrix rather than three.
        """
        parameters = self.parameters()
        if trainable_only:
            return sum(p.numel() for p in parameters if p.requires_grad)
        return sum(p.numel() for p in parameters)

    def parameter_breakdown(self) -> dict[str, int]:
        """Parameter count per top-level component, for the M3 accounting.

        Embeddings are reported under ``embeddings``; when tying is on, the output
        projection shares that matrix and is reported as 0 so the parts sum to the
        total.
        """
        seen: set[int] = set()
        breakdown: dict[str, int] = {}
        for name, module in (
            ("embeddings", self.src_embedding),
            ("tgt_embeddings", self.tgt_embedding),
            ("positional", nn.ModuleList([self.src_positional, self.tgt_positional])),
            ("encoder", self.encoder),
            ("decoder", self.decoder),
            ("output_projection", self.output_projection),
        ):
            total = 0
            for parameter in module.parameters():
                if id(parameter) in seen:
                    continue
                seen.add(id(parameter))
                total += parameter.numel()
            breakdown[name] = total
        return breakdown

    def extra_repr(self) -> str:
        return (
            f"vocab_size={self.vocab_size}, d_model={self.d_model}, "
            f"n_heads={self.n_heads}, norm_position={self.norm_position!r}, "
            f"share_embeddings={self.share_embeddings}, "
            f"parameters={self.count_parameters():,}"
        )
