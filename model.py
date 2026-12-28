import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optm
from torch.nn import CosineSimilarity
from adaptive import AdaptiveEdgeDecoder
from QA import AttentionLayer


class SpatialConditionedRegulatoryModule(nn.Module):
    """Lightweight spot-conditioned residual edge scorer.

    The module receives a spot context and the shared TF/target embeddings.
    It does not alter the IBAM encoder or the AMBM decoder, so the original
    global GENELink path remains available for the non-spatial baseline.
    """

    def __init__(self, context_dim, embed_dim, hidden_dim=None):
        super().__init__()
        hidden_dim = hidden_dim or max(16, 2 * embed_dim)
        self.context_encoder = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.edge_adjustment = nn.Sequential(
            nn.Linear(4 * embed_dim + hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
        )
        self.reset_parameters()

    def reset_parameters(self):
        for module in [self.context_encoder, self.edge_adjustment]:
            for layer in module:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight, gain=1.0)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)
        # Start as a small residual so the global decoder remains dominant.
        final = self.edge_adjustment[-1]
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    def forward(self, context, tf_embed, target_embed, edge_index, spot_chunk_size=None):
        if context.dim() != 2:
            raise ValueError("spatial context must have shape [spots, context_dim]")
        edge_index = edge_index.long()
        edge_tf = tf_embed[edge_index[:, 0]]
        edge_target = target_embed[edge_index[:, 1]]
        edge_feature = torch.cat([
            edge_tf,
            edge_target,
            edge_tf - edge_target,
            edge_tf * edge_target,
        ], dim=1)

        if spot_chunk_size is None or spot_chunk_size <= 0:
            spot_chunk_size = context.size(0)
        outputs = []
        for start in range(0, context.size(0), spot_chunk_size):
            ctx = self.context_encoder(context[start:start + spot_chunk_size])
            ctx = ctx[:, None, :].expand(-1, edge_feature.size(0), -1)
            edges = edge_feature[None, :, :].expand(ctx.size(0), -1, -1)
            outputs.append(self.edge_adjustment(torch.cat([edges, ctx], dim=-1)).squeeze(-1))
        return torch.cat(outputs, dim=0)

class GENELink(nn.Module):
    def __init__(self,input_dim,hidden1_dim,hidden2_dim,hidden3_dim,output_dim,num_head1,num_head2,
                 alpha,device,type,reduction,interaction_scale=0.1, spatial_conditioned=False,
                 spatial_hidden_dim=None, spatial_context_dim=None):
        super(GENELink, self).__init__()
        self.num_head1 = num_head1
        self.num_head2 = num_head2
        self.device = device
        self.alpha = alpha
        self.type = type
        self.reduction = reduction
        self.interaction_scale = interaction_scale
        self.spatial_conditioned = spatial_conditioned
        self.spatial_hidden_dim = spatial_hidden_dim
        self.spatial_context_dim = spatial_context_dim or input_dim

        if self.reduction == 'mean':
            self.hidden1_dim = hidden1_dim
            self.hidden2_dim = hidden2_dim
        elif self.reduction == 'concate':
            self.hidden1_dim = num_head1*hidden1_dim
            self.hidden2_dim = num_head2*hidden2_dim


        self.ConvLayer1 = [AttentionLayer(input_dim,hidden1_dim,alpha,interaction_scale=interaction_scale) for _ in range(num_head1)]
        for i, attention in enumerate(self.ConvLayer1):
            self.add_module('ConvLayer1_AttentionHead{}'.format(i),attention)

        self.ConvLayer2 = [AttentionLayer(self.hidden1_dim,hidden2_dim,alpha,interaction_scale=interaction_scale) for _ in range(num_head2)]
        for i, attention in enumerate(self.ConvLayer2):
            self.add_module('ConvLayer2_AttentionHead{}'.format(i),attention)

        self.tf_linear1 = nn.Linear(hidden2_dim,hidden3_dim)
        self.target_linear1 = nn.Linear(hidden2_dim,hidden3_dim)

        self.tf_linear2 = nn.Linear(hidden3_dim,output_dim)
        self.target_linear2 = nn.Linear(hidden3_dim, output_dim)

        if self.type in ['MLP', 'pair_mlp', 'PAIR_MLP']:
            self.linear = nn.Sequential(
                nn.Linear(4 * output_dim, 2 * output_dim),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(2 * output_dim, 1)
            )

        elif self.type in ['adaptive', 'Adaptive', 'sim_adaptive']:
            self.adaptive_decoder = AdaptiveEdgeDecoder(
                embed_dim=output_dim,
                hidden_dim=2 * output_dim,
                dropout=0.1
            )

        if self.spatial_conditioned:
            self.scrm = SpatialConditionedRegulatoryModule(
                context_dim=self.spatial_context_dim,
                embed_dim=output_dim,
                hidden_dim=spatial_hidden_dim,
            )
        
        self.reset_parameters()

    def reset_parameters(self):
        for attention in self.ConvLayer1:
            attention.reset_parameters()

        for attention in self.ConvLayer2:
            attention.reset_parameters()

        nn.init.xavier_uniform_(self.tf_linear1.weight,gain=1.414)
        nn.init.xavier_uniform_(self.target_linear1.weight, gain=1.414)
        nn.init.xavier_uniform_(self.tf_linear2.weight, gain=1.414)
        nn.init.xavier_uniform_(self.target_linear2.weight, gain=1.414)
        
        if hasattr(self, 'linear'):
            for m in self.linear:
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight, gain=1.414)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def encode(self,x,adj):

        if self.reduction =='concate':
            x = torch.cat([att(x, adj) for att in self.ConvLayer1], dim=1)
            x = F.elu(x)

        elif self.reduction =='mean':
            x = torch.mean(torch.stack([att(x, adj) for att in self.ConvLayer1]), dim=0)
            x = F.elu(x)

        else:
            raise TypeError



        out = torch.mean(torch.stack([att(x, adj) for att in self.ConvLayer2]),dim=0)

        return out


    def decode(self, tf_embed, target_embed, adj=None, train_sample=None, 
               all_tf_embed=None, all_target_embed=None):

        if self.type == 'dot':
            prob = torch.mul(tf_embed, target_embed)
            prob = torch.sum(prob, dim=1).view(-1, 1)
            return prob

        elif self.type == 'cosine':
            prob = torch.cosine_similarity(tf_embed, target_embed, dim=1).view(-1, 1)
            return prob

        elif self.type in ['MLP', 'pair_mlp', 'PAIR_MLP']:
            h = torch.cat([
                tf_embed,
                target_embed,
                tf_embed - target_embed,
                tf_embed * target_embed
            ], dim=1)
            prob = self.linear(h)
            return prob

        elif self.type in ['adaptive', 'Adaptive', 'sim_adaptive']:
            if train_sample is None:
                raise ValueError("adaptive decoder requires train_sample.")
            
            # 优先使用 embedding 空间特征（推荐，无泄露）
            if all_tf_embed is not None and all_target_embed is not None:
                prob = self.adaptive_decoder(
                    tf_embed, 
                    target_embed, 
                    adj=None,
                    edge_index=train_sample[:, :2],
                    all_tf_embed=all_tf_embed,
                    all_target_embed=all_target_embed
                )
            else:
                raise ValueError(
                    "adaptive decoder requires one of:\n"
                    "  1. all_tf_embed + all_target_embed (recommended, no leakage)\n"
                    "  2. adj (old version, has leakage)"
                )
            return prob

        else:
            raise TypeError(r'{} is not available'.format(self.type))
        

    def forward(self,x,adj,train_sample):

        embed = self.encode(x,adj)

        tf_embed = self.tf_linear1(embed)
        tf_embed = F.leaky_relu(tf_embed)
        tf_embed = F.dropout(tf_embed,p=0.01)
        tf_embed = self.tf_linear2(tf_embed)
        tf_embed = F.leaky_relu(tf_embed)

        target_embed = self.target_linear1(embed)
        target_embed = F.leaky_relu(target_embed)
        target_embed = F.dropout(target_embed, p=0.01)
        target_embed = self.target_linear2(target_embed)
        target_embed = F.leaky_relu(target_embed)

        self.tf_ouput = tf_embed
        self.target_output = target_embed

        train_tf = tf_embed[train_sample[:,0]]
        train_target = target_embed[train_sample[:, 1]]

        # 传递全局 embedding 给 decode，以支持 embedding 空间特征提取（无泄露）
        pred = self.decode(
            train_tf, 
            train_target, 
            adj=adj, 
            train_sample=train_sample,
            all_tf_embed=tf_embed,      # 所有 TF 节点的 embedding
            all_target_embed=target_embed  # 所有 target 节点的 embedding
        )

        return pred

    def get_embedding(self):
        return self.tf_ouput, self.target_output

    def forward_spatial(self, x, adj, edge_index, spatial_context, spot_chunk_size=32,
                        edge_chunk_size=None):
        """Return spot-specific logits while keeping the global path intact.

        Args:
            x: gene-node features, shape ``[G, F]``.
            adj: gene graph adjacency.
            edge_index: candidate edges ``[E, 2]`` as ``(TF, Target)``.
            spatial_context: one context vector per spot, ``[N, F]``.
            spot_chunk_size: number of spots materialized at once.

        Returns:
            Tensor of shape ``[N, E]`` containing logits.
        """
        if not self.spatial_conditioned:
            raise RuntimeError("GENELink was created without spatial_conditioned=True")
        if spatial_context.size(1) != self.spatial_context_dim:
            raise ValueError(
                f"spatial context feature dimension {spatial_context.size(1)} "
                f"must match configured spatial_context_dim {self.spatial_context_dim}"
            )

        embed = self.encode(x, adj)
        tf_embed = F.leaky_relu(self.tf_linear2(F.dropout(
            F.leaky_relu(self.tf_linear1(embed)), p=0.01, training=self.training
        )))
        target_embed = F.leaky_relu(self.target_linear2(F.dropout(
            F.leaky_relu(self.target_linear1(embed)), p=0.01, training=self.training
        )))
        self.tf_ouput = tf_embed
        self.target_output = target_embed

        edge_index = edge_index.long()
        edge_tf = tf_embed[edge_index[:, 0]]
        edge_target = target_embed[edge_index[:, 1]]
        global_logits = self.decode(
            edge_tf,
            edge_target,
            adj=adj,
            train_sample=edge_index,
            all_tf_embed=tf_embed,
            all_target_embed=target_embed,
        ).squeeze(-1)
        adjustment = self.scrm(
            spatial_context,
            tf_embed,
            target_embed,
            edge_index,
            spot_chunk_size=spot_chunk_size,
        )
        return global_logits.unsqueeze(0) + adjustment
