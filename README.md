# MPA-GNN: Multi-Prior Anchored Graph Neural Networks

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Official PyTorch implementation of the paper: **Multi-Prior Anchored Graph Neural Networks for Robust and Adaptive Representation Learning**.

## 📖 Overview

Graph Neural Networks (GNNs) often struggle with real-world graphs characterized by **structural heterogeneity**—which refers to significant differences in topological patterns across subregions, rather than simply isolated subgraphs. 

To address this, we propose **MPA-GNN**, a unified framework designed for robust representation learning on complex graphs. MPA-GNN introduces a sparse Node-Anchor interaction mechanism for low-cost inter-substructure propagation and utilizes a multi-prior anchor initialization strategy to ensure spatial, semantic, and structural diversity.

### ✨ Key Features
* **Multi-Prior Anchor Initialization**: Employs a robust, multi-prior strategy that integrates spatial (clustering), structural (centrality), and semantic (latent proxies) priors to guarantee diverse anchor coverage, moving beyond purely heuristic selection methods.
* **Sparse Node-Anchor Interaction**: Achieves efficient global information expression and cross-substructure correlations without sacrificing fine-grained local details.
* **Structure-Aware Warm-up Strategy**: Decouples semantic learning from structural injection to prevent noise interference during early training stages.
