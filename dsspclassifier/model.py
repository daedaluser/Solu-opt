import torch, torch.nn as nn
from transformers import EsmModel

# 8 类 DSSP + 5 类特殊 token
ALPHABET_SS = "GHIBEST-"      # 0-7
SPECIAL_SS = {"eos": 8, "pad": 9, "mask": 10, "unknown": 11, "cls": 12}
ss2id = {c: i for i, c in enumerate(ALPHABET_SS)}
ss2id.update(SPECIAL_SS)


class SS8Classifier(nn.Module):
    def __init__(
        self, 
        model_name="/home/liaoge/esm2_3B", 
        num_classes=13,  # 8+5
        dropout=0.1,    # 增大 dropout
        freeze_layers=-1, # 冻结 ESM 底层
        use_cnn=False,    # 添加局部 CNN
        use_attention=False  # 添加自注意力
    ):
        super().__init__()
        self.num_classes = num_classes
        self.esm = EsmModel.from_pretrained(model_name)
        self.use_cnn = use_cnn
        self.use_attention = use_attention
        
        # 可选：冻结底层
        if freeze_layers is not None:
            for layer in self.esm.encoder.layer[:freeze_layers]:
                for p in layer.parameters():
                    p.requires_grad = False
        
        hidden = self.esm.config.hidden_size
        
        # 1D-CNN 提取局部结构特征（捕捉相邻残基相互作用）
        if use_cnn:
            self.local_conv = nn.Sequential(
                nn.Conv1d(hidden, 256, kernel_size=5, padding=2, groups=4),  # 分组卷积
                nn.BatchNorm1d(256), # 序列维度归一化
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Conv1d(256, 256, kernel_size=3, padding=1, groups=4),
                nn.BatchNorm1d(256),  
                nn.GELU(),
            )
            conv_out_dim = 256
        else:
            conv_out_dim = 0
        
        # 多头自注意力（捕捉长程相互作用）
        if use_attention:
            self.self_attn = nn.MultiheadAttention(
                embed_dim=hidden,
                num_heads=8,
                dropout=dropout,
                batch_first=True
            )
            self.attn_ln = nn.LayerNorm(hidden)
            attn_out_dim = hidden
        else:
            attn_out_dim = 0
        
        # 特征融合维度
        fusion_dim = hidden + conv_out_dim + attn_out_dim
        
        # 改进的分类头（更深、带残差）
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)  # 输出 13 类
        )
        
        # 残差投影（如果维度不匹配）
        if fusion_dim != 256:
            self.residual_proj = nn.Linear(fusion_dim, 256)
        else:
            self.residual_proj = nn.Identity()
        
        self._init_weights()
    
    def _init_weights(self):
        """保守初始化"""
        for name, p in self.named_parameters():
            if 'esm' in name:
                continue
            if 'weight' in name and p.dim() >= 2:
                nn.init.xavier_uniform_(p, gain=0.5)
            elif 'bias' in name:
                nn.init.zeros_(p)
    
    def forward(self, input_ids, attention_mask=None, labels=None):
        """
        Args:
            input_ids: [B, L]
            attention_mask: [B, L] (1=有效, 0=padding)
            labels: [B, L] (可选)
        Returns:
            loss, logits 或仅 logits
        """
        # ESM 编码
        esm_out = self.esm(input_ids, attention_mask=attention_mask).last_hidden_state  # [B, L, H]
        B, L, H = esm_out.shape
        
        features = [esm_out]  # 收集多尺度特征
        
        # CNN 分支：提取局部特征
        if self.use_cnn:
            # [B, L, H] -> [B, H, L] -> [B, 256, L] -> [B, L, 256]
            conv_in = esm_out.transpose(1, 2)
            conv_out = self.local_conv(conv_in)
            conv_out = conv_out.transpose(1, 2)  # [B, L, 256]
            features.append(conv_out)
        
        # 自注意力分支：捕捉长程依赖
        if self.use_attention:
            # 使用 attention_mask 避免关注 padding
            if attention_mask is not None:
                # attention_mask 是 1/0，需要转成 boolean 或 float mask
                attn_mask = ~attention_mask.bool()  # True 表示 mask 掉
            else:
                attn_mask = None
            
            attn_out, _ = self.self_attn(esm_out, esm_out, esm_out, key_padding_mask=attn_mask)
            attn_out = self.attn_ln(esm_out + attn_out)  # 残差连接
            features.append(attn_out)
        
        # 特征融合
        if len(features) > 1:
            fused = torch.cat(features, dim=-1)  # [B, L, fusion_dim]
        else:
            fused = features[0]
        
        # 分类
        logits = self.classifier(fused)  # [B, L, 13]
        
        if labels is not None:
            # 有效位置掩码
            valid_mask = labels < 8
            
            # 计算损失（只算有效位置）
            loss_labels = labels.masked_fill(~valid_mask, -100)
            loss = nn.CrossEntropyLoss(ignore_index=-100)(
                logits.view(-1, self.num_classes),
                loss_labels.view(-1)
            )
            
            # 计算准确率（可选）
            with torch.no_grad():
                preds = logits.argmax(dim=-1)
                correct = (preds == labels) & valid_mask
                acc = correct.sum().float() / valid_mask.sum().float()
            
            return loss, logits, acc  # 或只返回 loss, logits

        return logits