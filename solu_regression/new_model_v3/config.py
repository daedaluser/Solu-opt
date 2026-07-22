"""
SoluRegV3-Dense 模型配置
纯 Dense Transformer，无 MoE
"""
import math
from dataclasses import dataclass
from typing import Optional


@dataclass
class SoluRegConfig:
    # ---------- Tokenizer (兼容 ESM2-3B) ----------
    vocab_size: int = 33
    max_seq_len: int = 2048
    pad_token_id: int = 1
    cls_token_id: int = 0
    mask_token_id: int = 32
    eos_token_id: int = 2

    # ---------- Dense Transformer Backbone ----------
    d_model: int = 768
    n_layers: int = 16
    n_heads: int = 12
    d_ff: int = 3072                 # Dense FFN 隐层维度 (wider than MoE per-expert)
    dropout: float = 0.1
    attention_dropout: float = 0.1
    ffn_dropout: float = 0.1         # FFN 专用 dropout
    use_gradient_checkpointing: bool = True
    pool_type: str = "mean"          # "mean" 或 "cls"
    rope_base: float = 10000.0

    # ---------- Regression Head ----------
    head_hidden: int = 512
    head_dropout: float = 0.1

    # ---------- Training ----------
    batch_size: int = 32
    learning_rate: float = 1e-4
    min_lr: float = 1e-6
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    num_epochs: int = 200
    warmup_epochs: int = 5
    early_stop_patience: int = 15

    # ---------- System ----------
    num_workers: int = 4
    use_amp: bool = True
    seed: int = 42
    world_size: int = 1
    rank: int = 0
    local_rank: int = 0
    dist_backend: str = "nccl"
    checkpoint_dir: str = "./checkpoints"
    log_interval: int = 50

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


def get_config(preset: str = "0.3B") -> SoluRegConfig:
    """
    Dense 预设规模。实际参数量估算：
      0.1B: ~80M  |  0.3B: ~250M  |  0.8B: ~540M  |  1B: ~920M
    """
    if preset == "0.1B":
        return SoluRegConfig(
            d_model=640, n_layers=12, n_heads=10,
            d_ff=2560, batch_size=64, learning_rate=2e-4,
        )
    elif preset == "0.3B":
        return SoluRegConfig(
            d_model=768, n_layers=24, n_heads=12,
            d_ff=5120, batch_size=16, learning_rate=1e-4,
        )
    elif preset == "0.8B":
        return SoluRegConfig(
            d_model=1024, n_layers=32, n_heads=16,
            d_ff=6144, batch_size=12, learning_rate=8e-5,
        )
    elif preset == "1B":
        return SoluRegConfig(
            d_model=1280, n_layers=40, n_heads=20,
            d_ff=6400, batch_size=8, learning_rate=6e-5,
        )
    else:
        raise ValueError(f"Unknown preset: {preset}. Choose from [0.1B, 0.3B, 0.8B, 1B]")