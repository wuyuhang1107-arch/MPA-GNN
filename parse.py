import argparse


def get_args():
    parser = argparse.ArgumentParser(description="HybridAGLGN Model Configuration")

    # Dataset and training
    parser.add_argument('--dataset', type=str, default='ogbn-arxiv', help='Dataset name')
    parser.add_argument('--runs', type=int, default=1, help='Number of repeated runs')
    parser.add_argument('--epochs', type=int, default=500, help='Number of training epochs')
    parser.add_argument('--gcn_lr', type=float, default=0.001, help='Learning rate for GCN parameters')
    parser.add_argument('--attn_lr', type=float, default=0.001, help='Learning rate for non-GCN parameters')

    # Model architecture
    parser.add_argument('--head_dim', type=int, default=128, help='Dimension per attention head')
    parser.add_argument('--num_heads', type=int, default=1, help='Number of attention heads')
    parser.add_argument('--num_anchors', type=int, default=20, help='Number of anchors')
    parser.add_argument('--num_layers', type=int, default=2, help='Number of HybridAGLGN layers')
    parser.add_argument('--gcn_layers', type=int, default=3, help='Number of GCN layers per branch')
    parser.add_argument('--gcn_norm', type=str, default='bn', choices=['bn', 'ln', 'none'], help='Normalization type in GCN')
    parser.add_argument('--gcn_res', action='store_true', help='Enable residual connection in GCN')

    # Structure encoding and fusion
    parser.add_argument('--use_struct_pe', action='store_true', help='Use structure positional encoding')
    parser.add_argument('--struct_fuse_mode', type=str, default='gate', choices=['add', 'concat', 'gate'], help='Fusion mode for structure encoding')
    parser.add_argument('--struct_use_mode', type=str, default='all', choices=['deg', 'pr', 'spe', 'all', 'none'], help='Which structural feature to use')
    parser.add_argument('--struct_alpha', type=float, default=1.0, help='Weight for structural encoding')

    # GCN enhancements
    parser.add_argument('--gcn_jk', action='store_true', help='Enable Jumping Knowledge in GCN')
    parser.add_argument('--gcn_pre_ln', action='store_true', help='Use pre-layernorm in GCN')

    # Dropouts
    parser.add_argument('--dropout_gcn', type=float, default=0.3, help='Dropout rate for GCN')
    parser.add_argument('--dropout_attn', type=float, default=0.3, help='Dropout rate for Attention')
    parser.add_argument('--dropout_struct', type=float, default=0.3, help='Dropout rate for Structure Encoding')

    # Warm-up
    parser.add_argument('--warmup_epochs', type=int, default=50, help='Warmup epochs for disabling struct bias')

    # Evaluation metric
    parser.add_argument('--eval_metric', type=str, default='acc', choices=['acc', 'auc'], help='Evaluation metric to use: acc or auc')
    parser.add_argument('--use_gcn_only', action='store_true', help='Only use GCN branch (ablation)')
    parser.add_argument('--disable_struct_gate', action='store_true', help='Disable structural gate fusion (use residual add instead)')
    parser.add_argument('--disable_branch_gate', action='store_true', help='Disable branch gate fusion (use residual add instead)')
    parser.add_argument('--anchor_init', type=str, default='semantic',
                        choices=['random', 'degree', 'kmeans', 'semantic'],
                        help='Anchor initialization strategy')
    parser.add_argument('--gcn_backbone', type=str, default='gcn',
                        choices=['gcn', 'gat', 'sage', 'gin'],
                        help='Structure backbone: gcn (default), gat, sage, gin')
    # 在 parse.py 的 get_args 函数中添加：
    parser.add_argument('--pca_dim', type=int, default=2, help='PCA dimension for anchor initialization (default: 2)')
    # ==== 为应对审稿人新增的消融实验与可视化参数 ====

    # ==== 测试/推理专用参数 ====
    parser.add_argument('--checkpoint', type=str, default='best_model.pth', help='Path to the saved model weights')
    parser.add_argument('--transfer', action='store_true',
                        help='Enable transfer learning mode (filters out old anchors)')


    return parser.parse_args()


if __name__ == '__main__':
    args = get_args()
    print(args)
