import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import EsmModel, EsmTokenizer

# ------------------ 工具 ------------------
def _init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
        if m.bias is not None:
            nn.init.zeros_(m.bias)

# ------------------ MLA 核心 ------------------
class MLA(nn.Module):
    """
    多头潜在注意力：先把 KV 压缩成低维 latent，再展开；
    条件 KV 与主序列 KV 在 seq 维拼接，再做 attention
    """
    def __init__(self, hidden_dim, n_heads, cond_dim, kv_compress=4, attn_drop = 0.1, proj_drop = 0.1):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        assert hidden_dim % n_heads == 0
        self.scale = self.head_dim ** -0.5
        self.attn_drop = attn_drop
        self.proj_drop = proj_drop   # 也可直接传进来

        # 主序列投影
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.kv_compress = nn.Linear(hidden_dim, hidden_dim // kv_compress)  # 压缩
        self.kv_expand = nn.Linear(hidden_dim // kv_compress, hidden_dim * 2)  # 展开回 K,V

        # 条件投影
        self.cond_kv = nn.Linear(cond_dim, hidden_dim * 2)  # 直接产出 K,V

        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.apply(_init_weights)

    def forward(self, x, cond):
        """
        x:     [B, L, H]   主序列
        cond:  [B, Lc, Hc] 条件序列（已先 embed 好）
        """
        B, L, _ = x.shape
        Lc = cond.shape[1]

        # 1. 主序列 Q
        q = self.q_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)  # [B,nh,L,hd]

        # 2. 主序列 KV 压缩再展开
        latent = self.kv_compress(x)  # [B,L,H/k]  k:kv_compress 默认dim压缩/4
        kv = self.kv_expand(latent).view(B, L, 2, self.n_heads, self.head_dim) 
        k, v = kv[:, :, 0], kv[:, :, 1]  # 各 [B,L,nh,hd]
        k = k.transpose(1, 2)  # [B,nh,L,hd]
        v = v.transpose(1, 2)

        # 3. 条件 KV
        kv_cond = self.cond_kv(cond).view(B, Lc, 2, self.n_heads, self.head_dim)
        kc, vc = kv_cond[:, :, 0], kv_cond[:, :, 1]  # [B,Lc,nh,hd]
        kc = kc.transpose(1, 2)  # [B,nh,Lc,hd]
        vc = vc.transpose(1, 2)

        # 4. 拼接
        k_cat = torch.cat([k, kc], dim=2)  # [B,nh,L+Lc,hd]
        v_cat = torch.cat([v, vc], dim=2)

        # 5. Attention
        scores = torch.matmul(q, k_cat.transpose(-2, -1)) * self.scale  # [B,nh,L,L+Lc]
        attn = F.softmax(scores, dim=-1)
        attn = F.dropout(attn, p=self.attn_drop, training=self.training) #self.training 是 nn.Module 的内置属性，由 PyTorch 框架自动管理
        out = torch.matmul(attn, v_cat)  # [B,nh,L,hd]
        out = out.transpose(1, 2).contiguous().view(B, L, -1)

        # 输出前再 drop 一次（可选，与 BERT/DeiT 相同）
        out = F.dropout(out, p=self.proj_drop, training=self.training)     # ← 新增
        out = out.transpose(1, 2).contiguous().view(B, L, -1)
        return self.out_proj(out)

        


# ------------------ DeepSeekMoE FFN ------------------
class MoEFeedForward(nn.Module):
    def __init__(self, hidden_dim, ffn_dim, num_experts=8, top_k=2, e_dropout=0.1):
        super().__init__()
        self.top_k = top_k
        self.gate = nn.Linear(hidden_dim, num_experts)
        self.experts = nn.ModuleList([
            nn.Sequential
            (
                nn.Linear(hidden_dim, ffn_dim),
                nn.GELU(),
                nn.Linear(ffn_dim, hidden_dim),
                nn.Dropout(e_dropout)
            ) for _ in range(num_experts)
        ])
        self.apply(_init_weights)

    def forward(self, x):
        # x: [B, L, H]
        B, L, H = x.shape
        score = self.gate(x)  # [B,L,E]
        top_w, top_idx = torch.topk(score, self.top_k, dim=-1)  # [B,L,k]，选出最大k个[B,L,2] 
        # torch.topk 默认就是按最后一维降序排列。
        top_w = F.softmax(top_w, dim=-1, dtype=torch.float32).type_as(x) #其权重和为1

        y = torch.zeros_like(x) #累加器，全零[B, L, H]
        for i in range(self.top_k):
            w = top_w[..., i:i+1]  # [B,L,1]
            eid = top_idx[..., i]   # [B,L]维度降1
            mask = F.one_hot(eid, num_classes=len(self.experts))  # [B,L,E] 0/1
            for e in range(len(self.experts)):
                if mask[..., e].any():
                    y = y + w * self.experts[e](x) * mask[..., e:e+1]
        return y


# ------------------ 单层 Transformer ------------------
class PGv3Block(nn.Module):
    def __init__(self, hidden_dim, n_heads, cond_dim, moe_kwargs):
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.attn = MLA(hidden_dim, n_heads, cond_dim)
        self.ffn  = MoEFeedForward(hidden_dim, **moe_kwargs)

    def forward(self, x, cond):
        x = x + self.attn(self.ln1(x), cond)
        x = x + self.ffn(self.ln2(x))
        return x


# ------------------ 条件嵌入器 ------------------

class CondEmbed(nn.Module):
    def __init__(self, hidden_dim=1024,
                 struct_vocab=13,          # 8 类结构 + 5 特殊符
                 max_len=302,
                 esm_model_dir="./esm2_t33_650M_UR50D",
                 freeze_esm=True):
        super().__init__()
        # 1. ESM2
        self.esm = EsmModel.from_pretrained(esm_model_dir, local_files_only=True)
        if freeze_esm:
            self.esm.requires_grad_(False)
        self.esm_proj = nn.Linear(1280, hidden_dim)
        self.max_len=max_len

        # 2. 二级结构
        self.struct_emb = nn.Embedding(struct_vocab, hidden_dim)
        self.struct_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim)
        )

        # 3. 特殊符 ID（与 ESM 一致）
        self.esm_tok = EsmTokenizer.from_pretrained(esm_model_dir,
                                                    local_files_only=True)
        self._cls_id = self.esm_tok.cls_token_id
        self._eos_id = self.esm_tok.eos_token_id
        self._pad_id = self.esm_tok.pad_token_id

        self.cond_emb_mlp = nn.Sequential(
            nn.Linear(hidden_dim*2, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )

    def _pad_left_right(self, ids, max_len):
        """头加 <cls>，尾加 <eos>，再 pad 到 max_len"""
        B, L = ids.shape
        # 先 eos
        ids = F.pad(ids, (0, 1), value=self._eos_id)   # [B, L+1]
        # 再 cls
        ids = F.pad(ids, (1, 0), value=self._cls_id)   # [B, L+2]
        # 再 pad 到 max_len
        pad_len = self.max_len - ids.shape[1]
        if pad_len > 0:
            ids = F.pad(ids, (0, pad_len), value=self._pad_id)
        return ids[:, :max_len]          # 保险截断

    def forward(self, target_seq, struct_seq):
        """
        target_seq: [B, 350]   肽链 ID（0-19 或你已偏移后的）
        struct_seq: [B, 350]   二级结构 ID（0-7 + 特殊符）
        """
        B, L = target_seq.shape
        device = target_seq.device

        # ---- 1. 肽链补齐 + ESM2 ----
        pep_ids = self._pad_left_right(target_seq, max_len=self.max_len+2)  # [B, 352]
        attn_mask = (pep_ids != self._pad_id).long()

        with torch.no_grad():
            esm_out = self.esm(pep_ids, attention_mask=attn_mask)
        # 取全部残基向量（去掉 <cls> 对应位置）
        pep_feat = esm_out.last_hidden_state[:, 1:self.max_len+1]  # [B, 352, 1280]
        pep_feat = self.esm_proj(pep_feat)              # [B, 352, H]

        # ---- 2. 二级结构补齐 & 嵌入 ----
        struct_ids = self._pad_left_right(struct_seq, max_len=self.max_len+2)
        struct_ids = struct_ids[:, 1:]   
        struct_feat = self.struct_emb(struct_ids)       # [B, 352, H]
        struct_feat = self.struct_mlp(struct_feat)      # [B, 352, H]

        # ---- 3. 沿最后一维拼接 ----
        cond_emb = torch.cat([pep_feat, struct_feat], dim=-1)  # [B, 352, 2*H]
        return self.cond_emb_mlp(cond_emb)


# ------------------ 完整去噪器 ------------------
class PGv3Denoiser0(nn.Module):
    def __init__(self, hidden_dim=1024, n_heads=16, num_layers=12, aa_vocab=33,
                 struct_vocab=12, moe_kwargs=None, cond_dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        moe_kwargs = moe_kwargs or dict(ffn_dim=4*hidden_dim, num_experts=4, top_k=2)
        self.input_proj = nn.Linear(aa_vocab, hidden_dim)  # 20 类氨基酸 + <pad>/<mask>/<bos>/<eos>
        self.cond_embed = CondEmbed(hidden_dim=hidden_dim,
                 struct_vocab=12,          # 8 类结构 + 4 特殊符
                 max_len=302,)
        self.adaLN_ts = nn.Linear(hidden_dim, hidden_dim * 2)   # 生成 scale/shift

        # 步长 MLP
        self.time_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        # 溶解度 MLP
        self.solu_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        # 融合层：t + solu → H
        self.cond_fuse = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        self.blocks = nn.ModuleList([
            PGv3Block(hidden_dim, n_heads, hidden_dim, moe_kwargs)
            for _ in range(num_layers)
        ])
        self.ln_out = nn.LayerNorm(hidden_dim)
        self.head   = nn.Linear(hidden_dim, aa_vocab)      # 预测噪声/下一 token


        # RoPE 预计算缓存（按 max_len 动态扩展）
        self.max_len_cached = 0
        self.register_buffer('inv_freq', None, persistent=False)

        self.apply(_init_weights)

    def _get_rope(self, L, device, dtype):
        if L > self.max_len_cached or self.inv_freq is None:
            self.max_len_cached = L
            self.inv_freq = 1.0 / (
                10000 ** (torch.arange(0, self.hidden_dim, 2, device=device, dtype=torch.float32) / self.hidden_dim)
            )
        t = torch.arange(L, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)          # [L, hidden_dim//2]
        emb = torch.cat([freqs, freqs], dim=-1)        # [L, hidden_dim]
        cos, sin = emb.cos().to(dtype), emb.sin().to(dtype)
        return cos, sin          # [L, hidden_dim]

    @staticmethod
    def rotate_half(x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([-x2, x1], dim=-1)

    def apply_rope(self, x, cos, sin):
        # x: [B, L, H]   cos/sin: [L, H]

        return x * cos.unsqueeze(0) + self.rotate_half(x) * sin.unsqueeze(0)

    def forward(self, x_noisy, struct, target, t, solu):
        # x_noisy: [B, L, 33]  struct: [B, Lc]  target: [B, Lc]  t: [B]  solu: [B]
        B, L, _ = x_noisy.shape
        device, dtype = x_noisy.device, x_noisy.dtype
        print(x_noisy.shape)

        x = self.input_proj(x_noisy)                 # [B, L, H]
        cond = self.cond_embed(struct, target)    # [B, Lc, H]

        # 3. 长度对齐（若 Lc ≠ L 用 Lc 算角度）
        Lc = cond.shape[1]
        cos, sin = self._get_rope(Lc, device, dtype)
        print(cond.shape)
        print(cos.shape)

        # 4. 给条件做 RoPE
        cond = self.apply_rope(cond, cos, sin)       # [B, Lc, H]

        s_emb = self.solu_mlp(solu.float().view(B, 1))      # [B, H]
        t_emb = self.time_mlp(t.float().view(B, 1))         # [B, H]
        ts_emb = self.cond_fuse(torch.cat([t_emb, s_emb], dim=1))  # [B, H]
        ts_emb = ts_emb.unsqueeze(1).expand(-1, Lc, -1)     # [B, Lc, H]

        # 5. 用 ts_emb 生成 scale & shift
        shift_scale = self.adaLN_ts(ts_emb)          # 一个小线性层：H → 2H
        shift, scale = shift_scale.chunk(2, dim=-1)  # 各 [B, Lc, H]
        cond = cond * (1 + scale) + shift            # AdaLN 公式
        print(cond.shape)

        # 6. 主序列 RoPE
        if L == Lc:
            x = self.apply_rope(x, cos, sin)         # 同长度直接复用
        else:
            cos_x, sin_x = self._get_rope(L, device, dtype)
            x = self.apply_rope(x, cos_x, sin_x)

        for blk in self.blocks:
            x = blk(x, cond)
        x = self.ln_out(x)
        return self.head(x)                          # [B, L, 33]

class PGv3Denoiser(nn.Module):
    def __init__(self, hidden_dim=1024, n_heads=16, num_layers=12, aa_vocab=33,
                 struct_vocab=12, moe_kwargs=None, cond_dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        moe_kwargs = moe_kwargs or dict(ffn_dim=4*hidden_dim, num_experts=4, top_k=2)

        # ------ 1. 序列输入 ------
        self.input_proj = nn.Linear(aa_vocab, hidden_dim)

        # ------ 2. 二级结构标签嵌入（离散 token ⇒向量） ------
        self.struct_embed = nn.Embedding(struct_vocab, hidden_dim)

        # ------ 3. 时间 + 溶解度融合 ------
        self.time_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.solu_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.cond_fuse = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # ------ 4. AdaLN：融合后条件 ⇒ scale/shift ------
        self.adaLN_ts = nn.Linear(hidden_dim, hidden_dim * 2)

        # ------ 5. 主干 & 头 ------
        self.blocks = nn.ModuleList([
            PGv3Block(hidden_dim, n_heads, hidden_dim, moe_kwargs)
            for _ in range(num_layers)
        ])
        self.ln_out   = nn.LayerNorm(hidden_dim)
        self.head     = nn.Linear(hidden_dim, aa_vocab)

        # ------ 6. RoPE 缓存 ------
        self.max_len_cached = 0
        self.register_buffer('inv_freq', None, persistent=False)

        self.apply(_init_weights)

    # ---------------- RoPE 工具 ----------------
    def _get_rope(self, L, device, dtype):
        if L > self.max_len_cached or self.inv_freq is None:
            self.max_len_cached = L
            self.inv_freq = 1.0 / (
                10000 ** (torch.arange(0, self.hidden_dim, 2, device=device, dtype=torch.float32) / self.hidden_dim)
            )
        t = torch.arange(L, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)

    @staticmethod
    def rotate_half(x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([-x2, x1], dim=-1)

    def apply_rope(self, x, cos, sin):
        return x * cos.unsqueeze(0) + self.rotate_half(x) * sin.unsqueeze(0)

    # ---------------- 前向：只留 struct + solu + t ----------------
    def forward(self, x_noisy, struct, t, solu):
        """
        x_noisy: [B, L, 33]  one-hot 带噪序列
        struct : [B, L]      二级结构标签（0-11）
        t      : [B]         时间步
        solu   : [B]         溶解度值
        return : [B, L, 33]  logits
        """
        B, L, _ = x_noisy.shape
        device, dtype = x_noisy.device, x_noisy.dtype

        # 1. 序列 embedding
        x = self.input_proj(x_noisy)                       # [B, L, H]

        # 2. 二级结构 per-token embedding
        struct_vec = self.struct_embed(struct)             # [B, L, H]

        # 3. 全局条件：t + solu
        t_emb = self.time_mlp(t.float().view(B, 1))        # [B, H]
        s_emb = self.solu_mlp(solu.float().view(B, 1))     # [B, H]
        ts_emb = self.cond_fuse(torch.cat([t_emb, s_emb], dim=1)).unsqueeze(1)  # [B, 1, H]

        # 4. AdaLN：生成 scale/shift 并作用于 struct 特征
        shift_scale = self.adaLN_ts(ts_emb)                # [B, 1, 2H]
        scale, shift = shift_scale.chunk(2, dim=-1)        # 各 [B, 1, H]
        cond = struct_vec * (1 + scale) + shift            # [B, L, H]

        # 5. RoPE on 序列 & 条件（同长度）
        cos, sin = self._get_rope(L, device, dtype)
        x   = self.apply_rope(x, cos, sin)
        cond= self.apply_rope(cond, cos, sin)

        # 6. 主干
        for blk in self.blocks:
            x = blk(x, cond)
        x = self.ln_out(x)
        return self.head(x)                                # [B, L, 33]

# ------------------ 快速冒烟测试 ------------------
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    B, L, Lc = 32, 300, 300         # 主序列长度 64，条件序列长度 16
    model = PGv3Denoiser().to(device) #x_noisy, struct, target, t, solu
    x_noisy = torch.randn(B, L, 33).to(device)
    x = torch.randint(0, 8, (B,Lc)).to(device)
    s = torch.randint(0, 8, (B,Lc)).to(device)
    g = torch.rand(B).to(device)  # 优化目标（溶解度、pLDDT 等）
    t = torch.randint(0, 64, (B,)).to(device)

    # with torch.no_grad():
    from torch.amp import autocast, GradScaler
    scaler = GradScaler()
    with autocast(device_type='cuda'):
        out = model(x_noisy, s, t, g)
    print("out:", out.shape)   # 应为 [B, L, 20]
    print("活跃参数量:", sum(p.numel() for p in model.parameters()))
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("可训练参数量:", trainable_params)
    input(1)