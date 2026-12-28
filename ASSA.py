import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optm

class AttentionLayer(nn.Module):
    """
    Graph-constrained Adaptive Sparse Self-Attention Layer

    This layer replaces the original dense neighbor aggregation in GAT.
    It first computes Q-K attention scores under graph adjacency constraints,
    then adaptively keeps only the top-ranked neighbors for each node.

    Difference from standard GAT:
        Standard GAT:
            all graph neighbors participate in aggregation.

        This layer:
            only the most relevant graph neighbors are selected and aggregated.
    """

    def __init__(
        self,
        input_dim,
        output_dim,
        alpha=0.2,
        bias=True,
        keep_ratio=0.93,
        attn_dropout=0.1,
        feat_dropout=0.1,
        use_ffn=True
    ):
        super(AttentionLayer, self).__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.alpha = alpha
        self.keep_ratio = keep_ratio
        self.attn_dropout = attn_dropout
        self.feat_dropout = feat_dropout
        self.use_ffn = use_ffn

        self.q_proj = nn.Linear(input_dim, output_dim, bias=False)
        self.k_proj = nn.Linear(input_dim, output_dim, bias=False)
        self.v_proj = nn.Linear(input_dim, output_dim, bias=False)

        if input_dim != output_dim:
            self.res_proj = nn.Linear(input_dim, output_dim, bias=False)
        else:
            self.res_proj = nn.Identity()

        self.res_scale = nn.Parameter(torch.tensor(0.1))

        self.norm1 = nn.LayerNorm(output_dim)
        self.norm2 = nn.LayerNorm(output_dim)

        if use_ffn:
            self.ffn = nn.Sequential(
                nn.Linear(output_dim, 2 * output_dim),
                nn.GELU(),
                nn.Dropout(feat_dropout),
                nn.Linear(2 * output_dim, output_dim)
            )
            self.ffn_scale = nn.Parameter(torch.tensor(0.1))

        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(output_dim))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.q_proj.weight, gain=1.414)
        nn.init.xavier_uniform_(self.k_proj.weight, gain=1.414)
        nn.init.xavier_uniform_(self.v_proj.weight, gain=1.414)

        if isinstance(self.res_proj, nn.Linear):
            nn.init.xavier_uniform_(self.res_proj.weight, gain=1.414)

        if self.use_ffn:
            for m in self.ffn:
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight, gain=1.414)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

        if self.bias is not None:
            self.bias.data.fill_(0)

    def _build_graph_mask(self, adj):
        """
        Build graph-constrained attention mask.

        The attention is only computed on graph-connected nodes.
        A self-loop is added internally to avoid isolated-node issues.
        """
        if adj.is_sparse:
            A = adj.to_dense()
        else:
            A = adj

        A = (A > 0).float()

        num_nodes = A.size(0)
        I = torch.eye(num_nodes, device=A.device, dtype=A.dtype)

        A = ((A + I) > 0).float()
        return A

    def _adaptive_sparse_mask(self, score, graph_mask):
        """
        Select top-ranked neighbors for each node under graph constraints.

        score:      [N, N]
        graph_mask: [N, N], 1 means candidate neighbor, 0 means masked node

        keep_ratio controls the proportion of valid graph neighbors retained.
        """
        num_nodes = score.size(0)

        valid_count = graph_mask.sum(dim=1)
        keep_num = torch.ceil(valid_count * self.keep_ratio).long()
        keep_num = torch.clamp(keep_num, min=1, max=num_nodes)

        masked_score = score.masked_fill(graph_mask <= 0, -1e9)

        sorted_score, sorted_index = torch.sort(masked_score, dim=1, descending=True)

        rank = torch.arange(num_nodes, device=score.device).view(1, -1)
        keep_sorted = rank < keep_num.view(-1, 1)

        sparse_mask = torch.zeros_like(graph_mask).bool()
        sparse_mask.scatter_(1, sorted_index, keep_sorted)

        sparse_mask = sparse_mask & (graph_mask > 0)

        return sparse_mask.float()

    def forward(self, x, adj):
        """
        x:   [num_nodes, input_dim]
        adj: sparse or dense adjacency matrix
        """
        graph_mask = self._build_graph_mask(adj)

        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        score = torch.matmul(Q, K.t()) / (self.output_dim ** 0.5)
        score = F.leaky_relu(score, negative_slope=self.alpha)

        sparse_mask = self._adaptive_sparse_mask(score, graph_mask)

        sparse_score = score.masked_fill(sparse_mask <= 0, -1e9)

        attention = F.softmax(sparse_score, dim=1)
        attention = F.dropout(attention, p=self.attn_dropout, training=self.training)

        h = torch.matmul(attention, V)

        residual = self.res_proj(x)
        h = self.norm1(residual + self.res_scale * h)

        if self.use_ffn:
            h_ffn = self.ffn(h)
            h = self.norm2(h + self.ffn_scale * h_ffn)

        h = F.leaky_relu(h, negative_slope=self.alpha)
        h = F.normalize(h, p=2, dim=1)

        if self.bias is not None:
            h = h + self.bias

        return h