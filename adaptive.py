import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optm
from torch.nn import CosineSimilarity

class AdaptiveEdgeDecoder(nn.Module):
    def __init__(self, embed_dim, hidden_dim=None, dropout=0.1):
        super(AdaptiveEdgeDecoder, self).__init__()

        if hidden_dim is None:
            hidden_dim = 2 * embed_dim

        self.embed_dim = embed_dim

        # Branch 1: similarity branch
        self.sim_branch = nn.Sequential(
            nn.Linear(2 * embed_dim + 1, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

        # Branch 2: interaction branch
        self.inter_branch = nn.Sequential(
            nn.Linear(4 * embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

        # Branch 3: path evidence branch
        self.path_branch = nn.Sequential(
            nn.Linear(2, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )

        # Similarity-guided gate
        self.gate = nn.Sequential(
            nn.Linear(4 * embed_dim + 1 + 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3)
        )
        

        self.reset_parameters()

    def reset_parameters(self):
        for module in [self.sim_branch, self.inter_branch, self.path_branch, self.gate]:
            for m in module:
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight, gain=1.414)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def _embedding_structural_features(self, all_tf_embed, all_target_embed, edge_index, temp=0.1):
        """
        all_tf_embed:     所有 TF 节点的 embedding  [N_tf, D]
        all_target_embed: 所有 target 节点的 embedding [N_tg, D]
        edge_index:       查询边 [batch_size, 2]
        temp:             softmax 温度参数
        
        返回: [batch_size, 2] 近似的二阶特征
        """
        u = edge_index[:, 0].long()
        v = edge_index[:, 1].long()

        eu = all_tf_embed[u]           # [B, D]
        ev = all_target_embed[v]       # [B, D]

        # 一阶特征：直接余弦相似度（代替原始边）
        sim_1 = F.cosine_similarity(eu, ev, dim=1).view(-1, 1)  # [B, 1]

        # 二阶近似：通过 embedding 内积分布近似 common neighbor
        # 思想：两个节点的 embedding 已编码了它们的邻域信息
        # 用与所有其他节点的相似度分布的重叠来衡量"共同邻居"
        
        # 计算 u 与所有 TF 的相似度分布
        sim_u_to_tfs = torch.matmul(eu, all_tf_embed.t())      # [B, N_tf]
        soft_u = torch.softmax(sim_u_to_tfs / temp, dim=1)    # [B, N_tf]

        # 计算 v 与所有 TF 的相似度分布（通过 target embedding 投影）
        sim_v_to_tfs = torch.matmul(ev, all_tf_embed.t())      # [B, N_tf]
        soft_v = torch.softmax(sim_v_to_tfs / temp, dim=1)    # [B, N_tf]

        # 近似 common neighbor：两个分布的加权重叠
        approx_common = (soft_u * soft_v).sum(dim=1, keepdim=True)  # [B, 1]

        path_feat = torch.cat([sim_1, approx_common], dim=1)  # [B, 2]
        return path_feat

    def _path_features(self, adj, edge_index):
        """
        [已弃用] 原始 adj-based 特征计算（保留用于兼容）
        此方法会导致训练/测试信息泄露，建议改用 _embedding_structural_features
        """
        if adj.is_sparse:
            A = adj.to_dense()
        else:
            A = adj

        A = (A > 0).float()

        u = edge_index[:, 0].long()
        v = edge_index[:, 1].long()

        # two-hop path evidence: A^2[u, v]
        A2 = torch.matmul(A, A)
        two_hop = A2[u, v].view(-1, 1)

        # common neighbor / jaccard
        Nu = A[u]
        Nv = A[v]

        common = (Nu * Nv).sum(dim=1, keepdim=True)
        union = ((Nu + Nv) > 0).float().sum(dim=1, keepdim=True)
        jaccard = common / (union + 1e-8)

        path_feat = torch.cat([two_hop, jaccard], dim=1)
        return path_feat

    def forward(self, tf_embed, target_embed, adj=None, edge_index=None, 
                all_tf_embed=None, all_target_embed=None):
        """
        自适应解码器，支持两种模式：
        
        模式 1（推荐）：用 embedding 空间特征
            输入：tf_embed, target_embed（对应 edge_index 的 embedding）
                 all_tf_embed, all_target_embed（所有节点的 embedding）
                 edge_index（边索引）
        
        Args:
            tf_embed: [batch_size, dim] TF 嵌入
            target_embed: [batch_size, dim] target 嵌入
            adj: 邻接矩阵（可选）
            edge_index: [batch_size, 2] 边索引
            all_tf_embed: [N_tf, dim] 所有 TF 节点嵌入（可选）
            all_target_embed: [N_tg, dim] 所有 target 节点嵌入（可选）
        
        Returns:
            final_score: [batch_size, 1] 预测得分
        """
        cosine = F.cosine_similarity(tf_embed, target_embed, dim=1).view(-1, 1)

        sim_feat = torch.cat([
            tf_embed,
            target_embed,
            cosine
        ], dim=1)

        inter_feat = torch.cat([
            tf_embed,
            target_embed,
            tf_embed - target_embed,
            tf_embed * target_embed
        ], dim=1)


        path_feat = self._embedding_structural_features(all_tf_embed, all_target_embed, edge_index)

        gate_feat = torch.cat([
            tf_embed,
            target_embed,
            torch.abs(tf_embed - target_embed),
            tf_embed * target_embed,
            cosine,
            path_feat
        ], dim=1)

        s_sim = self.sim_branch(sim_feat)
        s_inter = self.inter_branch(inter_feat)
        s_path = self.path_branch(path_feat)

        scores = torch.cat([s_sim, s_inter, s_path], dim=1)

        weight = F.softmax(self.gate(gate_feat), dim=1)

        final_score = torch.sum(weight * scores, dim=1, keepdim=True)

        return final_score