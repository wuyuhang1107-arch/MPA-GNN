import torch
import torch.nn as nn


from backbones import GATBranch, GraphSAGEBranch, GINBranch, GCNBranch
from modules import StructPE, AnchorBranch


# === 融合层 ===
class HybridAGLGNLayer(nn.Module):
    def __init__(self, in_dim, out_dim, num_anchors=8, num_heads=1, init_anchors=None,
                 use_struct_bias=True, struct_fuse_mode="gate", struct_use_mode="all", struct_alpha=1.0,
                 gcn_norm="bn", gcn_res=True, use_struct_pe=True, gcn_layers=1, gcn_jk=False, gcn_pre_ln=False,
                 dropout_gcn=0.2, dropout_attn=0.2, dropout_struct=0.2, use_gcn_only=False, gcn_backbone="gcn"):
        super().__init__()
        self.use_struct_pe = use_struct_pe
        self.struct_fuse_mode = struct_fuse_mode
        self.struct_use_mode = struct_use_mode
        self.alpha = struct_alpha
        self.use_gcn_only = use_gcn_only
        self.gcn_branch_type = gcn_backbone

        if self.use_struct_pe:
            self.struct_encoder = StructPE(out_dim, dropout_struct)

        if self.use_struct_pe and struct_fuse_mode == "concat":
            self.input_proj = nn.Linear(in_dim + out_dim, out_dim)
        else:
            self.input_proj = nn.Linear(in_dim, out_dim)

        self.gate_fuse = nn.Sequential(nn.Linear(out_dim * 2, out_dim), nn.Sigmoid())
        self.branch_fuse_gate = nn.Sequential(nn.Linear(out_dim * 2, out_dim), nn.Sigmoid())

        # 选择主干网络
        if gcn_backbone == 'gat':
            self.gcn_branch = GATBranch(out_dim, out_dim, num_layers=gcn_layers, heads=num_heads, dropout=dropout_gcn)
        elif gcn_backbone == 'sage':
            self.gcn_branch = GraphSAGEBranch(out_dim, out_dim, num_layers=gcn_layers, dropout=dropout_gcn)
        elif gcn_backbone == 'gin':
            self.gcn_branch = GINBranch(out_dim, out_dim, num_layers=gcn_layers, dropout=dropout_gcn)
        else:
            self.gcn_branch = GCNBranch(
                in_dim=out_dim, out_dim=out_dim, num_layers=gcn_layers, use_norm=gcn_norm,
                use_res=gcn_res, pre_ln=gcn_pre_ln, use_jk=gcn_jk, dropout_gcn=dropout_gcn
            )

        if not self.use_gcn_only:
            self.anchor_branch = AnchorBranch(out_dim, num_anchors, num_heads, init_anchors,
                                              use_struct_bias=use_struct_bias and use_struct_pe,
                                              dropout_attn=dropout_attn)

        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x, edge_index, deg=None, pr=None, spe=None, warmup=False):
        struct_pe = None
        if self.use_struct_pe and not warmup and deg is not None:
            # Note: struct_alpha passed here is a global fixed scaler for the input.
            struct_pe = self.struct_encoder(deg, pr, spe, mode=self.struct_use_mode) * self.alpha
            if self.struct_fuse_mode == "add":
                x = self.input_proj(x) + struct_pe
            elif self.struct_fuse_mode == "gate":
                x_proj = self.input_proj(x)
                gate = self.gate_fuse(torch.cat([x_proj, struct_pe], dim=-1))
                x = x_proj + gate * struct_pe
            elif self.struct_fuse_mode == "concat":
                x = self.input_proj(torch.cat([x, struct_pe], dim=-1))
            else:
                x = self.input_proj(x)
        else:
            x = self.input_proj(x)

        x_gcn = self.gcn_branch(x, edge_index)

        if self.use_gcn_only:
            return self.norm(x_gcn)

        x_att = self.anchor_branch(x, struct_pe if (self.use_struct_pe and not warmup) else None)
        fusion_gate = self.branch_fuse_gate(torch.cat([x_gcn, x_att], dim=-1))
        out = fusion_gate * x_gcn + (1 - fusion_gate) * x_att
        return self.norm(out)

    def reset_parameters(self):
        self.input_proj.reset_parameters()
        for layer in self.gate_fuse:
            if hasattr(layer, 'reset_parameters'): layer.reset_parameters()
        for layer in self.branch_fuse_gate:
            if hasattr(layer, 'reset_parameters'): layer.reset_parameters()
        self.gcn_branch.reset_parameters()
        if not self.use_gcn_only:
            self.anchor_branch.reset_parameters()
        self.norm.reset_parameters()
        if self.use_struct_pe:
            self.struct_encoder.reset_parameters()


# === 顶层模型 HybridAGLGN ===
class HybridAGLGN(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers=3, num_anchors=8, num_heads=1,
                 anchor_init=None, struct_fuse_mode="gate", struct_use_mode="all", struct_alpha=1.0,
                 gcn_norm="bn", gcn_res=True, use_struct_pe=True, gcn_layers=1, gcn_jk=False, gcn_pre_ln=False,
                 dropout_gcn=0.2, dropout_attn=0.2, dropout_struct=0.2, use_gcn_only=False, gcn_backbone="gcn"):
        super().__init__()
        self.use_struct_pe = use_struct_pe
        self.layers = nn.ModuleList()

        for i in range(num_layers):
            input_dim = (
                in_dim + hidden_dim if i == 0 and struct_fuse_mode == "concat" and use_struct_pe
                else in_dim if i == 0
                else hidden_dim
            )
            self.layers.append(HybridAGLGNLayer(
                input_dim, hidden_dim,
                num_anchors=num_anchors,
                num_heads=num_heads,
                init_anchors=anchor_init,
                use_struct_bias=True,
                struct_fuse_mode=struct_fuse_mode,
                struct_use_mode=struct_use_mode,
                struct_alpha=struct_alpha,
                gcn_norm=gcn_norm,
                gcn_res=gcn_res,
                use_struct_pe=use_struct_pe,
                gcn_layers=gcn_layers,
                gcn_jk=gcn_jk,
                gcn_pre_ln=gcn_pre_ln,
                dropout_gcn=dropout_gcn,
                dropout_attn=dropout_attn,
                dropout_struct=dropout_struct,
                use_gcn_only=use_gcn_only,
                gcn_backbone=gcn_backbone
            ))

        self.classifier = nn.Linear(hidden_dim, out_dim)

    def forward(self, x, edge_index, deg=None, pr=None, spe=None, epoch=None, warmup_epochs=30):
        for layer in self.layers:
            x = layer(x, edge_index, deg, pr, spe, warmup=(epoch is not None and epoch < warmup_epochs))
        return self.classifier(x)

    def reset_parameters(self):
        for layer in self.layers:
            if hasattr(layer, 'reset_parameters'): layer.reset_parameters()
        self.classifier.reset_parameters()