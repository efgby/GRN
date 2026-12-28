import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionLayer(nn.Module):
    """
    AFT-style Attention Layer for replacing the original GAT-style
    concatenation attention in scGNN.

    Input:
        x   : [num_nodes, input_dim]
        adj : sparse or dense adjacency matrix, kept for interface compatibility

    Output:
        output_data : [num_nodes, output_dim]

    Main idea:
        Original scGNN:
            h = XW
            e_ij = LeakyReLU(a^T [h_i || h_j])
            attention = softmax(mask(e_ij, A))
            output = attention @ h

        This version:
            Q = XWq
            K = XWk
            V = XWv
            global context = sum_j exp(K_j) * V_j / sum_j exp(K_j)
            output_i = sigmoid(Q_i) * global_context_i

    Notes:
        1. This version does not force graph mask by default.
        2. It avoids dense QK pairwise attention scores.
        3. It removes F.normalize to preserve embedding magnitude.
        4. It keeps residual connection, LayerNorm, FFN, and LeakyReLU.
    """

    def __init__(
        self,
        input_dim,
        output_dim,
        alpha=0.2,
        bias=True,
        attn_dropout=0.1,
        feat_dropout=0.1,
        use_ffn=True,
        use_graph_gate=True
    ):
        super(AttentionLayer, self).__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.alpha = alpha
        self.attn_dropout = attn_dropout
        self.feat_dropout = feat_dropout
        self.use_ffn = use_ffn
        self.use_graph_gate = use_graph_gate

        self.q_proj = nn.Linear(input_dim, output_dim, bias=False)
        self.k_proj = nn.Linear(input_dim, output_dim, bias=False)
        self.v_proj = nn.Linear(input_dim, output_dim, bias=False)

        self.out_proj = nn.Linear(output_dim, output_dim, bias=False)

        if input_dim != output_dim:
            self.res_proj = nn.Linear(input_dim, output_dim, bias=False)
        else:
            self.res_proj = nn.Identity()

        self.norm1 = nn.LayerNorm(output_dim)
        self.norm2 = nn.LayerNorm(output_dim)

        self.res_scale = nn.Parameter(torch.tensor(1.0))

        if self.use_ffn:
            self.ffn = nn.Sequential(
                nn.Linear(output_dim, 2 * output_dim),
                nn.GELU(),
                nn.Dropout(feat_dropout),
                nn.Linear(2 * output_dim, output_dim)
            )
            self.ffn_scale = nn.Parameter(torch.tensor(1.0))

        if self.use_graph_gate:
            self.graph_gate = nn.Sequential(
                nn.Linear(output_dim, output_dim),
                nn.Sigmoid()
            )

        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(output_dim))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.q_proj.weight, gain=1.414)
        nn.init.xavier_uniform_(self.k_proj.weight, gain=1.414)
        nn.init.xavier_uniform_(self.v_proj.weight, gain=1.414)
        nn.init.xavier_uniform_(self.out_proj.weight, gain=1.414)

        if isinstance(self.res_proj, nn.Linear):
            nn.init.xavier_uniform_(self.res_proj.weight, gain=1.414)

        if self.use_ffn:
            for m in self.ffn:
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight, gain=1.414)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

        if self.use_graph_gate:
            for m in self.graph_gate:
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight, gain=1.414)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

        if self.bias is not None:
            self.bias.data.fill_(0)

    def _build_dense_adj(self, adj, device, dtype):
        if adj is None:
            return None

        if adj.is_sparse:
            A = adj.to_dense()
        else:
            A = adj

        A = (A > 0).to(device=device, dtype=dtype)

        num_nodes = A.size(0)
        I = torch.eye(num_nodes, device=device, dtype=dtype)
        A = ((A + I) > 0).to(dtype=dtype)

        return A

    def forward(self, x, adj=None):
        """
        x:   [num_nodes, input_dim]
        adj: sparse or dense adjacency matrix
        """

        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        K = torch.clamp(K, min=-10.0, max=10.0)

        exp_K = torch.exp(K)
        numerator = exp_K * V
        denominator = exp_K + 1e-8

        global_context = numerator.sum(dim=0, keepdim=True) / denominator.sum(dim=0, keepdim=True)
        global_context = global_context.expand_as(V)

        h = torch.sigmoid(Q) * global_context

        if self.use_graph_gate and adj is not None:
            A = self._build_dense_adj(adj, device=x.device, dtype=x.dtype)

            degree = A.sum(dim=1, keepdim=True).clamp(min=1.0)
            neigh_context = torch.matmul(A, V) / degree

            gate = self.graph_gate(V)
            h = gate * h + (1.0 - gate) * neigh_context

        h = F.dropout(h, p=self.attn_dropout, training=self.training)
        h = self.out_proj(h)

        residual = self.res_proj(x)
        h = self.norm1(residual + self.res_scale * h)

        if self.use_ffn:
            h_ffn = self.ffn(h)
            h = self.norm2(h + self.ffn_scale * h_ffn)

        h = F.leaky_relu(h, negative_slope=self.alpha)

        if self.bias is not None:
            h = h + self.bias

        return h