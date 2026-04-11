import torch
import torch.nn.functional as F

from sklearn.metrics import roc_auc_score

# 导入你拆分好的本地模块
from data_loader import load_dataset, split_masks
from anchor_init import initialize_anchors
from model import HybridAGLGN
from struct_feature_extractor import StructFeatureExtractor
from parse import get_args


def test_model():
    # ==== 1. 基础设置 ====
    args = get_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    hidden_dim = args.head_dim * args.num_heads

    # 🚀 动态获取权重文件路径，如果在 parse.py 没设置，默认找 'best_model.pth'
    checkpoint_path = getattr(args, 'checkpoint', 'best_model.pth')

    # 🚀 动态获取是否为迁移学习，如果在 parse.py 没设置，默认为 False
    is_transfer_learning = getattr(args, 'transfer', False)

    print(f"📥 正在加载数据集: {args.dataset}")
    dataset = load_dataset(args.dataset)
    data = dataset.data.to(device)

    # 如果需要划分 mask (为了保持测试集一致，最好固定随机种子)
    fixed_split = ['ogbn-arxiv', 'amazon-ratings', 'minesweeper', 'questions', 'roman-empire', 'tolokers', 'Actor',
                   'Squirrel', 'Chameleon']
    if args.dataset not in fixed_split:
        data = split_masks(data, seed=42)

    # ==== 2. 初始化锚点与结构特征 ====
    print("⚓ 正在初始化 Anchors 和结构特征...")
    anchor_init_raw = initialize_anchors(data, args.anchor_init, args.num_anchors, args, device)
    anchor_init = torch.nn.Linear(dataset.num_node_features, args.head_dim).to(device)(anchor_init_raw).detach()

    if args.use_struct_pe:
        deg, pr, spe = StructFeatureExtractor(num_anchors=args.num_anchors, anchor_method='pagerank').extract_all(data)
        deg, pr, spe = deg.to(device), pr.to(device), spe.to(device)
    else:
        deg = pr = spe = None

    # ==== 3. 实例化模型 ====
    print("🏗️ 正在构建模型架构...")
    model = HybridAGLGN(
        in_dim=dataset.num_node_features, hidden_dim=hidden_dim, out_dim=dataset.num_classes,
        num_layers=args.num_layers, num_anchors=args.num_anchors, num_heads=args.num_heads,
        anchor_init=anchor_init, struct_fuse_mode=args.struct_fuse_mode, struct_use_mode=args.struct_use_mode,
        struct_alpha=args.struct_alpha, gcn_norm=args.gcn_norm if args.gcn_norm != 'none' else None,
        gcn_res=args.gcn_res, use_struct_pe=args.use_struct_pe, gcn_layers=args.gcn_layers,
        gcn_jk=args.gcn_jk, gcn_pre_ln=args.gcn_pre_ln, dropout_gcn=args.dropout_gcn,
        dropout_attn=args.dropout_attn, dropout_struct=args.dropout_struct,
        use_gcn_only=args.use_gcn_only, gcn_backbone=args.gcn_backbone,
    ).to(device)

    # ==== 4. 加载权重字典 ====
    print(f"📂 正在加载权重: {checkpoint_path}")
    try:
        state_dict = torch.load(checkpoint_path, map_location=device)
    except FileNotFoundError:
        print(f"\n❌ 错误: 找不到权重文件 '{checkpoint_path}'。")
        print("请检查文件路径，或通过命令行参数指定，例如: python test.py --checkpoint your_model.pth\n")
        return

    if is_transfer_learning:
        # 场景二：迁移到新数据集，过滤掉旧图的 anchors 权重
        filtered_dict = {k: v for k, v in state_dict.items() if 'anchors' not in k}
        model.load_state_dict(filtered_dict, strict=False)
        print("⚠️ 检测到跨数据集测试 (--transfer)，已过滤旧图 Anchors 权重。")
    else:
        # 场景一：在原图上测试，完全加载
        model.load_state_dict(state_dict)
        print("✅ 权重完全加载成功。")

    # ==== 5. 进行测试评估 ====
    print("🚀 开始进行推理评估...")
    model.eval()
    with torch.no_grad():
        out = model(data.x, data.edge_index, deg, pr, spe, epoch=100, warmup_epochs=0)

        # 计算测试集指标
        if args.eval_metric == 'auc':
            y_true = F.one_hot(data.y[data.test_mask], num_classes=dataset.num_classes).cpu().numpy()
            y_score = F.softmax(out[data.test_mask], dim=-1).cpu().numpy()
            score = roc_auc_score(y_true, y_score, average='macro', multi_class='ovr') if y_score.shape[1] > 1 else 0.0
        else:
            pred = out.argmax(dim=1)
            score = (pred[data.test_mask] == data.y[data.test_mask]).sum().item() / data.test_mask.sum().item()

    print("\n" + "=" * 40)
    print(f"📊 测试结果 ({args.eval_metric.upper()}): {score:.4f}")
    print("=" * 40 + "\n")


if __name__ == "__main__":
    test_model()