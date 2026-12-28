import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionLayer(nn.Module):
    """
    Graph-masked QK Attention with Expression-level Interaction Bias.

    Compared with the original scGNN-GAT:
        original GAT:
            e_ij = a^T [Wh_i || Wh_j]

        this layer:
            S_ij = Q_i K_j^T / sqrt(d) + gamma * b_ij

    where:
        b_ij = w^T (U_i ⊙ U_j)

    Main components:
        1. Q/K/V projection
        2. expression-level pairwise interaction bias
        3. graph mask with self-loop
        4. softmax attention
        5. attention @ V
        6. LeakyReLU
        7. L2 normalization
    """

    def __init__(
        self,
        input_dim,
        output_dim,
        alpha=0.2,
        bias=True,
        interaction_scale=0.1,
        attn_dropout=0.0
    ):
        super(AttentionLayer, self).__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.alpha = alpha
        self.interaction_scale = interaction_scale
        self.attn_dropout = attn_dropout

        self.q_proj = nn.Linear(input_dim, output_dim, bias=False)
        self.k_proj = nn.Linear(input_dim, output_dim, bias=False)
        self.v_proj = nn.Linear(input_dim, output_dim, bias=False)

        self.u_proj = nn.Linear(input_dim, output_dim, bias=False)
        self.inter_score = nn.Linear(output_dim, 1, bias=False)

        self.gamma = nn.Parameter(torch.tensor(float(interaction_scale)))

        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(output_dim))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.q_proj.weight, gain=1.414)
        nn.init.xavier_uniform_(self.k_proj.weight, gain=1.414)
        nn.init.xavier_uniform_(self.v_proj.weight, gain=1.414)
        nn.init.xavier_uniform_(self.u_proj.weight, gain=1.414)
        nn.init.xavier_uniform_(self.inter_score.weight, gain=1.414)

        if self.bias is not None:
            self.bias.data.fill_(0)

    def _build_graph_mask(self, adj):
        if adj.is_sparse:
            A = adj.to_dense()
        else:
            A = adj

        A = (A > 0).float()
        num_nodes = A.size(0)
        I = torch.eye(num_nodes, device=A.device, dtype=A.dtype)

        graph_mask = ((A + I) > 0).float()
        return graph_mask

    def _pairwise_interaction_bias(self, U):
        """
        U: [N, output_dim]

        Return:
            bias_score: [N, N]

        b_ij = w^T (U_i ⊙ U_j)
        """
        num_nodes, dim = U.size()

        Ui = U.unsqueeze(1)
        Uj = U.unsqueeze(0)

        pair_inter = Ui * Uj
        bias_score = self.inter_score(pair_inter).squeeze(-1)

        return bias_score

    def forward(self, x, adj):
        """
        x:   [num_nodes, input_dim]
        adj: sparse or dense adjacency matrix

        return:
            h: [num_nodes, output_dim]
        """
        graph_mask = self._build_graph_mask(adj)

        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)
        U = self.u_proj(x)

        qk_score = torch.matmul(Q, K.t()) / (self.output_dim ** 0.5)

        inter_bias = self._pairwise_interaction_bias(U)

        score = qk_score + self.gamma * inter_bias
        score = F.leaky_relu(score, negative_slope=self.alpha)

        masked_score = score.masked_fill(graph_mask <= 0, -1e9)

        attention = F.softmax(masked_score, dim=1)

        if self.attn_dropout > 0:
            attention = F.dropout(
                attention,
                p=self.attn_dropout,
                training=self.training
            )

        h = torch.matmul(attention, V)

        h = F.leaky_relu(h, negative_slope=self.alpha)
        h = F.normalize(h, p=2, dim=1)

        if self.bias is not None:
            h = h + self.bias

        return h