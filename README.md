# 机器学习理论大作业：基于LightGCN的图协同过滤推荐实验
## 实验简介
本实验基于ReChorus推荐系统框架完成复现，选取Grocery_and_Gourmet_Food、Beauty两个公开电商数据集。实现BPRMF、LightGCN两种协同过滤算法，采用BPR成对排序损失优化，使用Recall、NDCG作为评价指标。数据集由ReChorus框架提供。

## 实验1：BPRMF 与 LightGCN 对比
数据集：Grocery_and_Gourmet_Food
参数：emb_size=64，lr=0.001，epoch=50，batch_size=1024，n_layers=3（LightGCN）

### 测试结果
| 模型     | HR@5   | NDCG@5 | HR@10  | NDCG@10 | HR@20  | NDCG@20 | HR@50  | NDCG@50 |
| -------- | ------ | ------ | ------ | ------- | ------ | ------- | ------ | ------- |
| BPRMF    | 0.3186 | 0.2191 | 0.4278 | 0.2546  | 0.5367 | 0.2821  | 0.7479 | 0.3236  |
| LightGCN | 0.3740 | 0.2584 | 0.4980 | 0.2988  | 0.6174 | 0.3288  | 0.8202 | 0.3689  |

### 分析
LightGCN基于图卷积，利用用户‑物品交互图的高阶邻居信息，相比仅做隐向量排序学习的BPRMF，在全部召回指标上均有提升，证明协同过滤中图结构信息的有效性。

### 运行说明
本实验基于ReChorus框架，两个实验笔记本：
- BPRMF.ipynb：BPRMF矩阵分解模型
- LightGCN.ipynb：LightGCN图卷积协同过滤模型

## 实验2：LightGCN 在 Beauty 数据集
数据集：Beauty
参数：emb_size=64，lr=0.001，epoch=50，batch_size=1024，n_layers=3

### 测试结果
| 模型     | Recall@20 | NDCG@20 |
| -------- | --------- | ------- |
| LightGCN | 0.0595    | 0.0240  |

### 分析
LightGCN在Beauty数据集上取得最优Recall@20=0.0595，NDCG@20=0.0240。训练过程损失与评价指标存在震荡，原因是未加入L2正则、学习率偏大、每个epoch负样本固定，梯度更新不稳定。后续可以通过增加正则项、降低学习率、动态负采样来稳定训练过程。

### 运行说明
本实验为独立实现版本，脚本文件：
- lightgcn_beauty.py：LightGCN图卷积协同过滤模型

## 环境依赖
pandas
numpy
torch
<img width="497" height="223" alt="image" src="https://github.com/user-attachments/assets/f0702646-75ff-4eea-a582-88558a60193e" />

