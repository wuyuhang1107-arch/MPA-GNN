
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, SAGEConv, GINConv

# === GAT 分支封装模块 ===
class GATBranch(nn.Module):
    def __init__(self, in_dim, out_dim, num_layers=2, heads=4, use_norm='bn', use_res=True, pre_ln=False, use_jk=False, dropout=0.2):
        super().__init__()
        self.use_res = use_res
        self.use_jk = use_jk
        self.pre_ln = pre_ln
        self.heads = heads
        self.num_layers = num_layers

        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.res_projs = nn.ModuleList()
        self.pre_ln_layers = nn.ModuleList()

        for i in range(num_layers):
            in_c = in_dim if i == 0 else out_dim * heads
            self.layers.append(GATConv(in_c, out_dim, heads=heads, dropout=dropout))

            if use_norm == 'bn':
                self.norms.append(nn.BatchNorm1d(out_dim * heads))
            elif use_norm == 'ln':
                self.norms.append(nn.LayerNorm(out_dim * heads))
            else:
                self.norms.append(nn.Identity())

            if use_res:
                self.res_projs.append(nn.Linear(in_c, out_dim * heads) if in_c != out_dim * heads else nn.Identity())
            else:
                self.res_projs.append(nn.Identity())

            self.pre_ln_layers.append(nn.LayerNorm(in_c) if pre_ln else nn.Identity())

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        outputs = []
        for i in range(self.num_layers):
            res = self.res_projs[i](x)
            x = self.pre_ln_layers[i](x)
            x = self.layers[i](x, edge_index)
            x = self.norms[i](x)
            x = F.elu(x)
            x = self.dropout(x)
            x = x + res if self.use_res else x
            if self.use_jk:
                outputs.append(x)
        return sum(outputs) if self.use_jk else x

    def reset_parameters(self):
        for conv in self.layers: conv.reset_parameters()
        for norm in self.norms:
            if hasattr(norm, 'reset_parameters'): norm.reset_parameters()
        for proj in self.res_projs:
            if isinstance(proj, nn.Linear): proj.reset_parameters()
        for pre_ln in self.pre_ln_layers:
            if isinstance(pre_ln, nn.LayerNorm): pre_ln.reset_parameters()

# === GraphSAGE 分支封装模块 ===
class GraphSAGEBranch(nn.Module):
    def __init__(self, in_dim, out_dim, num_layers=2, use_norm='bn', use_res=True, pre_ln=False, use_jk=False, dropout=0.2):
        super().__init__()
        self.use_res = use_res
        self.use_jk = use_jk
        self.pre_ln = pre_ln
        self.num_layers = num_layers

        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.res_projs = nn.ModuleList()
        self.pre_ln_layers = nn.ModuleList()

        for i in range(num_layers):
            layer_in_dim = in_dim if i == 0 else out_dim
            self.layers.append(SAGEConv(layer_in_dim, out_dim))

            if use_norm == 'bn':
                self.norms.append(nn.BatchNorm1d(out_dim))
            elif use_norm == 'ln':
                self.norms.append(nn.LayerNorm(out_dim))
            else:
                self.norms.append(nn.Identity())

            if use_res:
                self.res_projs.append(nn.Linear(layer_in_dim, out_dim) if layer_in_dim != out_dim else nn.Identity())
            else:
                self.res_projs.append(nn.Identity())

            self.pre_ln_layers.append(nn.LayerNorm(layer_in_dim) if pre_ln else nn.Identity())

        self.act = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        outputs = []
        for i in range(self.num_layers):
            res = self.res_projs[i](x)
            x = self.pre_ln_layers[i](x)
            x = self.layers[i](x, edge_index)
            x = self.norms[i](x)
            x = self.act(x)
            x = self.dropout(x)
            x = x + res if self.use_res else x
            if self.use_jk:
                outputs.append(x)
        return sum(outputs) if self.use_jk else x

    def reset_parameters(self):
        for conv in self.layers: conv.reset_parameters()
        for norm in self.norms:
            if hasattr(norm, 'reset_parameters'): norm.reset_parameters()
        for proj in self.res_projs:
            if isinstance(proj, nn.Linear): proj.reset_parameters()
        for pre_ln in self.pre_ln_layers:
            if isinstance(pre_ln, nn.LayerNorm): pre_ln.reset_parameters()

# === GIN 分支封装模块 ===
class GINBranch(nn.Module):
    def __init__(self, in_dim, out_dim, num_layers=2, use_norm='bn', use_res=True, pre_ln=False, use_jk=False, dropout=0.2):
        super().__init__()
        self.use_res = use_res
        self.use_jk = use_jk
        self.pre_ln = pre_ln
        self.num_layers = num_layers

        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.res_projs = nn.ModuleList()
        self.pre_ln_layers = nn.ModuleList()

        for i in range(num_layers):
            in_c = in_dim if i == 0 else out_dim
            mlp = nn.Sequential(nn.Linear(in_c, out_dim), nn.ReLU(), nn.Linear(out_dim, out_dim))
            self.layers.append(GINConv(mlp))

            if use_norm == 'bn':
                self.norms.append(nn.BatchNorm1d(out_dim))
            elif use_norm == 'ln':
                self.norms.append(nn.LayerNorm(out_dim))
            else:
                self.norms.append(nn.Identity())

            if use_res:
                self.res_projs.append(nn.Linear(in_c, out_dim) if in_c != out_dim else nn.Identity())
            else:
                self.res_projs.append(nn.Identity())

            self.pre_ln_layers.append(nn.LayerNorm(in_c) if pre_ln else nn.Identity())

        self.dropout = nn.Dropout(dropout)
        self.act = nn.ReLU()

    def forward(self, x, edge_index):
        outputs = []
        for i in range(self.num_layers):
            res = self.res_projs[i](x)
            x = self.pre_ln_layers[i](x)
            x = self.layers[i](x, edge_index)
            x = self.norms[i](x)
            x = self.act(x)
            x = self.dropout(x)
            x = x + res if self.use_res else x
            if self.use_jk:
                outputs.append(x)
        return sum(outputs) if self.use_jk else x

    def reset_parameters(self):
        for conv in self.layers: conv.reset_parameters()
        for norm in self.norms:
            if hasattr(norm, 'reset_parameters'): norm.reset_parameters()
        for proj in self.res_projs:
            if isinstance(proj, nn.Linear): proj.reset_parameters()
        for pre_ln in self.pre_ln_layers:
            if isinstance(pre_ln, nn.LayerNorm): pre_ln.reset_parameters()

# === GCN 分支封装模块 ===
class GCNBranch(nn.Module):
    def __init__(self, in_dim, out_dim, num_layers=1, use_norm='bn', use_res=True, pre_ln=False, use_jk=False, dropout_gcn=0.2):
        super().__init__()
        self.use_res = use_res
        self.use_jk = use_jk
        self.pre_ln = pre_ln
        self.num_layers = num_layers

        self.gcn_layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.res_projs = nn.ModuleList()
        self.pre_ln_layers = nn.ModuleList()

        for i in range(num_layers):
            layer_in_dim = in_dim if i == 0 else out_dim
            self.gcn_layers.append(GCNConv(layer_in_dim, out_dim))

            if use_norm == 'bn':
                self.norms.append(nn.BatchNorm1d(out_dim))
            elif use_norm == 'ln':
                self.norms.append(nn.LayerNorm(out_dim))
            else:
                self.norms.append(nn.Identity())

            if use_res:
                self.res_projs.append(nn.Linear(layer_in_dim, out_dim) if layer_in_dim != out_dim else nn.Identity())
            else:
                self.res_projs.append(nn.Identity())

            self.pre_ln_layers.append(nn.LayerNorm(layer_in_dim) if pre_ln else nn.Identity())

        self.act = nn.ReLU()
        self.dropout = nn.Dropout(dropout_gcn)

    def forward(self, x, edge_index):
        outputs = []
        for i in range(self.num_layers):
            res = self.res_projs[i](x)
            x = self.pre_ln_layers[i](x)
            x = self.gcn_layers[i](x, edge_index)
            x = self.norms[i](x)
            x = self.act(x)
            x = self.dropout(x)
            x = x + res if self.use_res else x
            if self.use_jk:
                outputs.append(x)
        return sum(outputs) if self.use_jk else x

    def reset_parameters(self):
        for conv in self.gcn_layers: conv.reset_parameters()
        for norm in self.norms:
            if hasattr(norm, 'reset_parameters'): norm.reset_parameters()
        for proj in self.res_projs:
            if isinstance(proj, nn.Linear): proj.reset_parameters()
        for pre_ln in self.pre_ln_layers:
            if isinstance(pre_ln, nn.LayerNorm): pre_ln.reset_parameters()