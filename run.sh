# ==============================================================================
# 1. 异质图 - 带有分布挑战 (Heterophilous with Distributional Challenges)
# ==============================================================================


python main.py --dataset minesweeper --runs 10 --epochs 2000 --gcn_lr 0.005 --attn_lr 0.005 --head_dim 32 --num_heads 1 --num_anchors 70 --num_layers 4 --gcn_layers 3 --gcn_norm bn --gcn_res   --struct_use_mode none --dropout_gcn 0.5 --dropout_attn 0.8 --dropout_struct 0.4  --eval_metric auc --gcn_pre_ln


python main.py --dataset tolokers --runs 10 --epochs 800 --gcn_lr 0.005 --attn_lr 0.005 --head_dim 64 --num_heads 1 --num_anchors 200 --num_layers 2 --gcn_layers 2 --gcn_norm ln --gcn_pre_ln  --gcn_res  --struct_use_mode none   --dropout_gcn 0.2 --dropout_attn 0.1 --dropout_struct 0.2  --eval_metric auc


# ==============================================================================
# 2. 异质图 - 标准/清理后的划分 (Fixed/Cleaned Splits - Heterophilous)
# ==============================================================================


python main.py --dataset Squirrel --runs 10 --epochs 500 --gcn_lr 0.005 --attn_lr 0.005 --head_dim 128 --num_heads 1 --num_anchors 200 --num_layers 2 --gcn_norm bn --dropout_gcn 0.55 --dropout_attn 0.3 --dropout_struct 0.2 --eval_metric acc --use_struct_pe --gcn_jk


python main.py --dataset Chameleon --runs 10 --epochs 200 --gcn_lr 0.005 --attn_lr 0.003 --head_dim 64 --num_heads 1 --num_anchors 140 --num_layers 5 --gcn_layers 3 --gcn_norm bn --gcn_jk --gcn_res --use_struct_pe --struct_fuse_mode gate --struct_use_mode all   --dropout_gcn 0.65 --dropout_attn 0.4 --dropout_struct 0.2 --warmup_epochs 50 --eval_metric acc


python main.py --dataset Actor --runs 10 --epochs 500 --gcn_lr 0.005 --attn_lr 0.001 --head_dim 256 --num_heads 1 --num_anchors 180 --num_layers 2 --gcn_layers 2 --gcn_norm none --gcn_jk --gcn_res --gcn_pre_ln  --use_struct_pe --struct_fuse_mode gate --struct_use_mode all   --dropout_gcn 0.85 --dropout_attn 0.85 --dropout_struct 0.45 --warmup_epochs 50 --eval_metric acc


python main.py --dataset DeezerEurope --runs 10 --epochs 1000 --gcn_lr 0.001 --attn_lr 0.001 --head_dim 64 --num_heads 1 --num_anchors 170 --num_layers 3 --gcn_layers 3 --gcn_norm ln --gcn_jk --gcn_res  --use_struct_pe --struct_fuse_mode gate --struct_use_mode all   --dropout_gcn 0.1 --dropout_attn 0.1 --dropout_struct 0.2 --warmup_epochs 50 --eval_metric acc

# ==============================================================================
# 3. 同质图 - 随机划分 (Random Splits - Homophilous)
# ==============================================================================


python main.py --dataset CS --runs 10 --epochs 1500 --gcn_lr 0.001 --attn_lr 0.001 --head_dim 128 --num_heads 1 --num_anchors 70 --num_layers 3 --gcn_layers 2 --gcn_norm none --gcn_res --gcn_jk  --struct_fuse_mode gate --struct_use_mode none --dropout_gcn 0.5 --dropout_attn 0.5 --dropout_struct 0.3  --eval_metric acc

python main.py --dataset Physics --runs 10 --epochs 1500 --gcn_lr 0.005 --attn_lr 0.005 --head_dim 64 --num_heads 2 --num_anchors 70 --num_layers 2 --gcn_layers 2 --gcn_norm ln --gcn_res --struct_fuse_mode gate --struct_use_mode none --dropout_gcn 0.5 --dropout_attn 0.9 --dropout_struct 0.5 --warmup_epochs 50 --eval_metric acc --gcn_jk

python main.py --dataset Photo --runs 10 --epochs 1000 --gcn_lr 0.001 --attn_lr 0.001 --head_dim 128 --num_heads 1 --num_anchors 100 --num_layers 2 --gcn_layers 5 --gcn_norm ln  --gcn_res  --struct_use_mode none   --dropout_gcn 0.4 --dropout_attn 0.2 --dropout_struct 0.5  --eval_metric acc --gcn_jk
