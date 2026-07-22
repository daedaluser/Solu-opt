"""
SoluRegV2-Dense 核心模型
纯 Dense Pre-Norm Transformer + RoPE + 深层回归头
输入接口: forward(input_ids, attention_mask) -> [B, 1] Tensor
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
try:
    from .config import SoluRegConfig, get_config
except ImportError:
    from config import SoluRegConfig, get_config


# ==================== RoPE ====================
class RotaryPositionalEmbedding(nn.Module):
    """旋转位置编码 (RoPE)，支持变长序列外推"""
    def __init__(self, dim: int, max_seq_len: int = 2048, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self.max_seq_len = max_seq_len
        self._precompute(max_seq_len)

    def _precompute(self, seq_len: int, device="cpu"):
        t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    def rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., :x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
        return torch.cat((-x2, x1), dim=-1)

    def forward(self, q: torch.Tensor, k: torch.Tensor, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.cos_cached.shape[2]:
            self._precompute(seq_len * 2, device=q.device)
        cos = self.cos_cached[:, :, :seq_len, :].to(q.dtype)
        sin = self.sin_cached[:, :, :seq_len, :].to(q.dtype)
        q_embed = (q * cos) + (self.rotate_half(q) * sin)
        k_embed = (k * cos) + (self.rotate_half(k) * sin)
        return q_embed, k_embed


# ==================== Components ====================
class FeedForward(nn.Module):
    """Dense FFN: GELU 激活，训练稳定"""
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(self.dropout(self.act(self.w1(x))))


class MultiHeadAttention(nn.Module):
    def __init__(self, config: SoluRegConfig):
        super().__init__()
        assert config.d_model % config.n_heads == 0
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(config.d_model, config.d_model)
        self.k_proj = nn.Linear(config.d_model, config.d_model)
        self.v_proj = nn.Linear(config.d_model, config.d_model)
        self.o_proj = nn.Linear(config.d_model, config.d_model)

        self.rope = RotaryPositionalEmbedding(self.head_dim, config.max_seq_len, config.rope_base)
        self.attn_dropout = nn.Dropout(config.attention_dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, L, D = x.shape
        Q = self.q_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

        Q, K = self.rope(Q, K, seq_len=L)

        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        if attention_mask is not None:
            mask = attention_mask[:, None, None, :].bool()
            scores = scores.masked_fill(~mask, float("-inf"))

        attn = F.softmax(scores, dim=-1, dtype=torch.float32).to(scores.dtype)
        attn = self.attn_dropout(attn)
        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        out = self.o_proj(out)
        out = self.resid_dropout(out)
        return out


class TransformerBlock(nn.Module):
    """Pre-Norm Transformer Block (Dense FFN)"""
    def __init__(self, config: SoluRegConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model, eps=1e-6)
        self.attn = MultiHeadAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model, eps=1e-6)
        self.ffn = FeedForward(config.d_model, config.d_ff, config.ffn_dropout)

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Self-attention + residual
        h = self.ln1(x)
        h = self.attn(h, attention_mask)
        x = x + h

        # Dense FFN + residual
        h = self.ln2(x)
        h = self.ffn(h)
        x = x + h
        return x


# ==================== Main Model ====================
class SoluRegV3(nn.Module):
    """
    SoluRegV3-Dense: 纯 Dense Transformer 肽链溶解度回归模型
    输入: input_ids [B, L], attention_mask [B, L] (ESM2-3B tokenizer 编码)
    输出: [B, 1] Tensor，范围 (0,1)，内部已含 Sigmoid
    """
    def __init__(self, config: SoluRegConfig):
        super().__init__()
        self.config = config

        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.ln_final = nn.LayerNorm(config.d_model, eps=1e-6)

        # Regression head
        self.reg_head = nn.Sequential(
            nn.LayerNorm(config.d_model, eps=1e-6),
            nn.Linear(config.d_model, config.head_hidden),
            nn.GELU(),
            nn.Dropout(config.head_dropout),
            nn.LayerNorm(config.head_hidden, eps=1e-6),
            nn.Linear(config.head_hidden, config.head_hidden // 2),
            nn.GELU(),
            nn.Dropout(config.head_dropout),
            nn.Linear(config.head_hidden // 2, 1),
            nn.Sigmoid(),
        )

        self._init_weights()

    def _init_weights(self):
        """保守初始化"""
        for name, p in self.named_parameters():
            if "embedding" in name and p.dim() >= 2:
                nn.init.normal_(p, mean=0.0, std=0.02)
            elif "weight" in name and p.dim() >= 2 and "ln" not in name and "norm" not in name:
                nn.init.xavier_uniform_(p, gain=math.sqrt(2.0 / (1.0 + 0.01)))
            elif "bias" in name:
                nn.init.zeros_(p)
            elif "ln" in name or "norm" in name:
                if "weight" in name:
                    nn.init.ones_(p)
                if "bias" in name:
                    nn.init.zeros_(p)

        # 回归头最后一层极小初始化
        final_linear = None
        for m in self.reg_head.modules():
            if isinstance(m, nn.Linear):
                final_linear = m
        if final_linear is not None:
            nn.init.normal_(final_linear.weight, mean=0.0, std=0.001)
            nn.init.zeros_(final_linear.bias)

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.embedding(input_ids)  # [B, L, D]

        for layer in self.layers:
            if self.config.use_gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(layer, x, attention_mask, use_reentrant=False)
            else:
                x = layer(x, attention_mask)

        x = self.ln_final(x)

        # Pooling
        if self.config.pool_type == "mean":
            if attention_mask is not None:
                mask = attention_mask.unsqueeze(-1).float()
                x = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-8)
            else:
                x = x.mean(dim=1)
        elif self.config.pool_type == "cls":
            x = x[:, 0]
        else:
            raise ValueError(f"Unknown pool_type: {self.config.pool_type}")

        return self.reg_head(x)  # [B, 1]，直接返回 Tensor

    def count_parameters(self) -> Tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable


# ==================== Quick Test ====================
if __name__ == "__main__":
    cfg = get_config("0.8B")
    model = SoluRegV3(cfg)
    total, trainable = model.count_parameters()
    print(f"[0.3B Preset] Total params: {total / 1e6:.1f}M, Trainable: {trainable / 1e6:.1f}M")

    # Dummy forward (ESM2 tokenizer format)
    dummy_input_ids = torch.randint(0, cfg.vocab_size, (2, 32))
    dummy_mask = torch.ones(2, 32, dtype=torch.long)
    out = model(dummy_input_ids, dummy_mask)
    print("Output shape:", out.shape, "Range:", out.min().item(), "~", out.max().item())