import torch
import torch.nn as nn
import math

# === 节点结构特征编码器 ===
class StructPE(nn.Module):
    def __init__(self, out_dim, dropout_struct=0.2):
        super().__init__()
        self.deg_encoder = nn.Sequential(nn.Linear(1, out_dim // 2), nn.ReLU(), nn.Linear(out_dim // 2, out_dim))
        self.pr_encoder = nn.Sequential(nn.Linear(1, out_dim // 2), nn.ReLU(), nn.Linear(out_dim // 2, out_dim))
        self.spe_encoder = None
        self.dropout = nn.Dropout(dropout_struct)

    def forward(self, deg, pr, spe, mode="all"):
        if mode == "none":
            return torch.zeros(deg.size(0), self.deg_encoder[-1].out_features, device=deg.device, dtype=deg.dtype)
        feature_dim = self.deg_encoder[-1].out_features
        if self.spe_encoder is None and spe is not None:
            self.spe_encoder = nn.Sequential(nn.Linear(spe.size(1), feature_dim), nn.ReLU()).to(spe.device)

        deg_emb = self.deg_encoder(deg.unsqueeze(-1)) if mode in ["deg", "all"] else 0
        pr_emb = self.pr_encoder(pr.unsqueeze(-1)) if mode in ["pr", "all"] else 0
        spe_emb = self.spe_encoder(spe) if mode in ["spe", "all"] else 0
        return self.dropout(deg_emb + pr_emb + spe_emb)

    def reset_parameters(self):
        for layer in self.deg_encoder:
            if hasattr(layer, 'reset_parameters'): layer.reset_parameters()
        for layer in self.pr_encoder:
            if hasattr(layer, 'reset_parameters'): layer.reset_parameters()
        if self.spe_encoder is not None:
            for layer in self.spe_encoder:
                if hasattr(layer, 'reset_parameters'): layer.reset_parameters()

# === 锚点注意力分支 (带有自适应结构偏差) ===
class AnchorBranch(nn.Module):
    def __init__(self, out_dim, num_anchors, num_heads, init_anchors=None, use_struct_bias=True, dropout_attn=0.2):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = out_dim // num_heads
        self.scale = math.sqrt(self.head_dim)

        self.proj_q = nn.Linear(out_dim, out_dim)
        self.proj_v = nn.Linear(out_dim, out_dim)
        self.anchor_update = nn.Linear(self.head_dim, self.head_dim)
        self.res_proj = nn.Linear(out_dim, out_dim)
        self.gate_fuse = nn.Sequential(nn.Linear(out_dim * 2, out_dim), nn.Sigmoid())

        if init_anchors is not None:
            init = init_anchors.unsqueeze(0).repeat(num_heads, 1, 1)
            self.anchors = nn.Parameter(init)
        else:
            self.anchors = nn.Parameter(torch.randn(num_heads, num_anchors, self.head_dim))

        self.struct_bias_proj = nn.Linear(out_dim, num_heads * num_anchors) if use_struct_bias else None
        self.dropout = nn.Dropout(dropout_attn)

        # Use alpha_logit to ensure alpha is learnable within (0, 1) via Sigmoid
        # Initialize to 0.0, so sigmoid(0.0) = 0.5 (Neutral start)
        self.alpha_logit = nn.Parameter(torch.tensor(0.0))

    def forward(self, x, struct_pe=None):
        N = x.size(0)
        Q = self.proj_q(x).view(N, self.num_heads, self.head_dim)
        V = self.proj_v(x).view(N, self.num_heads, self.head_dim)

        # Node → Anchor attention
        attn_node2anchor = torch.einsum("nhd,hmd->nhm", Q, self.anchors) / self.scale
        attn_node2anchor = torch.softmax(attn_node2anchor, dim=0)
        anchor_msg = torch.einsum("nhm,nhd->hmd", attn_node2anchor, V)
        anchor_enhanced = self.anchor_update(anchor_msg)

        # Anchor → Node attention
        attention_weights = torch.einsum("nhd,hmd->nhm", Q, anchor_enhanced) / self.scale

        # Apply Adaptive Structural Bias with Sigmoid Constraint
        if struct_pe is not None and self.struct_bias_proj is not None:
            struct_bias = self.struct_bias_proj(struct_pe).view(N, self.num_heads, -1)
            alpha = torch.sigmoid(self.alpha_logit)
            attention_weights += alpha * torch.tanh(struct_bias)

        attention_weights = torch.softmax(attention_weights, dim=-1)
        agg = torch.einsum("nhm,hmd->nhd", attention_weights, anchor_enhanced).reshape(N, -1)
        return agg

    def reset_parameters(self):
        self.proj_q.reset_parameters()
        self.proj_v.reset_parameters()
        self.anchor_update.reset_parameters()
        self.res_proj.reset_parameters()
        for layer in self.gate_fuse:
            if hasattr(layer, 'reset_parameters'): layer.reset_parameters()
        if self.struct_bias_proj is not None:
            self.struct_bias_proj.reset_parameters()
        nn.init.xavier_uniform_(self.anchors)
        nn.init.constant_(self.alpha_logit, 0.0)