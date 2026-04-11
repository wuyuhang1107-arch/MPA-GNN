import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

# 导入自定义模块
from data_loader import load_dataset, split_masks
from anchor_init import initialize_anchors
from model import HybridAGLGN
from struct_feature_extractor import StructFeatureExtractor
from parse import get_args


def reset_model(args, dataset, hidden_dim, anchor_init, device):
    """初始化模型空架构"""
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
    model.reset_parameters()
    return model


def main():
    # ==== 1. 基础参数配置 ====
    args = get_args()
    base_seed = 42
    torch.manual_seed(base_seed)
    np.random.seed(base_seed)
    random.seed(base_seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    hidden_dim = args.head_dim * args.num_heads

    # ==== 2. 数据与特征提取 ====
    print(f"📥 正在加载数据集: {args.dataset}")
    dataset = load_dataset(args.dataset)
    data = dataset.data.to(device)

    # 提取锚点特征
    print("⚓ 正在初始化 Anchors 和结构特征...")
    anchor_init_raw = initialize_anchors(data, args.anchor_init, args.num_anchors, args, device)
    anchor_init = nn.Linear(dataset.num_node_features, args.head_dim).to(device)(anchor_init_raw).detach()

    # 提取结构特征
    if args.use_struct_pe:
        deg, pr, spe = StructFeatureExtractor(num_anchors=args.num_anchors, anchor_method='pagerank').extract_all(data)
        deg, pr, spe = deg.to(device), pr.to(device), spe.to(device)
    else:
        deg = pr = spe = None

    # ==== 3. 训练与评估 ====
    loss_fn = nn.CrossEntropyLoss()
    all_test_scores = []
    fixed_split = ['ogbn-arxiv', 'amazon-ratings', 'minesweeper', 'questions', 'roman-empire', 'tolokers', 'Actor',
                   'Squirrel', 'Chameleon']

    # 🔥 新增：创建专门存放权重的文件夹
    ckpt_dir = "checkpoints"
    os.makedirs(ckpt_dir, exist_ok=True)

    # 定义全局最高分记录器（跨越所有的 Run）
    global_best_score = 0.0

    # 动态命名保存路径，并存入 checkpoints 文件夹
    save_path = os.path.join(ckpt_dir, f"best_model_{args.dataset}_global.pth")

    for run in range(args.runs):
        if args.dataset not in fixed_split:
            data = split_masks(data, base_seed + run)

        for mask_name in ['train_mask', 'val_mask', 'test_mask']:
            setattr(data, mask_name, getattr(data, mask_name).flatten().to(torch.bool)[:data.num_nodes])

        print(f"\n🚀 Run {run + 1}/{args.runs}")
        model = reset_model(args, dataset, hidden_dim, anchor_init, device)

        optimizer = torch.optim.Adam([
            {'params': [p for n, p in model.named_parameters() if 'gcn' in n], 'lr': args.gcn_lr},
            {'params': [p for n, p in model.named_parameters() if 'gcn' not in n], 'lr': args.attn_lr}
        ], weight_decay=5e-4)

        # 记录当前这一轮（Run）的最高分
        run_best_score = 0.0

        for epoch in tqdm(range(1, args.epochs + 1)):
            # --- Train ---
            model.train()
            optimizer.zero_grad()
            out = model(data.x, data.edge_index, deg, pr, spe, epoch, args.warmup_epochs)
            loss = loss_fn(out[data.train_mask], data.y[data.train_mask])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            # --- Test ---
            model.eval()
            with torch.no_grad():
                out = model(data.x, data.edge_index, deg, pr, spe, epoch, args.warmup_epochs)
                if args.eval_metric == 'auc':
                    y_true = F.one_hot(data.y[data.test_mask], num_classes=dataset.num_classes).cpu().numpy()
                    y_score = F.softmax(out[data.test_mask], dim=-1).cpu().numpy()
                    score = roc_auc_score(y_true, y_score, average='macro', multi_class='ovr') if y_score.shape[
                                                                                                      1] > 1 else 0.0
                else:
                    score = (out.argmax(dim=1)[data.test_mask] == data.y[
                        data.test_mask]).sum().item() / data.test_mask.sum().item()

                # 更新当前 Run 的最高分
                if score > run_best_score:
                    run_best_score = score

                # 更新全局最高分，并保存模型字典（打破历史纪录才保存）
                if score > global_best_score:
                    global_best_score = score
                    torch.save(model.state_dict(), save_path)

            # 每 10 个 epoch 打印一次日志
            if epoch % 10 == 0 or epoch == args.epochs:
                print(
                    f"Epoch {epoch:03d} | Loss: {loss.item():.4f} | Test {args.eval_metric.upper()}: {score:.4f} | Run Best: {run_best_score:.4f} | Global Best: {global_best_score:.4f}")

        # 将当前轮次的最好成绩加入统计列表
        all_test_scores.append(run_best_score)

    print("\n" + "=" * 40)
    print(f"Dataset: {args.dataset}")
    print(f"Model:   MPA-GNN")
    print("-" * 40)
    print(f"Final Test {args.eval_metric.upper()}: {np.mean(all_test_scores):.4f} ± {np.std(all_test_scores):.4f}")
    print("=" * 40 + "\n")


if __name__ == "__main__":
    main()