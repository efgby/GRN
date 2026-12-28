from torch.utils.data import DataLoader
import torch
import torch.nn.functional as F
from torch.optim import Adam
from model import GENELink
from torch.optim.lr_scheduler import StepLR
import scipy.sparse as sp
from utils import scRNADataset, load_data, adj2saprse_tensor, Evaluation,  Network_Statistic
import pandas as pd
from torch.utils.tensorboard import SummaryWriter
from PytorchTools import EarlyStopping
import numpy as np
import random
import glob
import os

import time
import argparse
from pathlib import Path
import traceback

parser = argparse.ArgumentParser()
parser.add_argument('--lr', type=float, default=3e-3, help='Initial learning rate.')
parser.add_argument('--epochs', type=int, default= 20, help='Number of epoch.')
parser.add_argument('--num_head', type=list, default=[3,3], help='Number of head attentions.')
parser.add_argument('--alpha', type=float, default=0.2, help='Alpha for the leaky_relu.')
parser.add_argument('--hidden_dim', type=int, default=[128,64,32], help='The dimension of hidden layer')
parser.add_argument('--output_dim', type=int, default=16, help='The dimension of latent layer')
parser.add_argument('--batch_size', type=int, default=256, help='The size of each batch')
parser.add_argument('--loop', type=bool, default=False, help='whether to add self-loop in adjacent matrix')
parser.add_argument('--seed', type=int, default=8, help='Random seed')
parser.add_argument('--Type', type=str, default='adaptive', help='score metric')
parser.add_argument('--flag', type=bool, default=False, help='the identifier whether to conduct causal inference')
parser.add_argument('--reduction',type=str,default='concate', help='how to integrate multihead attention')
parser.add_argument('--interaction_scale', type=float, default=0.1, help='Interaction scale for pairwise bias')
parser.add_argument('--hyperparameter_search', type=bool, default=True, help='whether to conduct hyperparameter search for interaction_scale')

args = parser.parse_args()
seed = args.seed
random.seed(args.seed)
torch.manual_seed(args.seed)
np.random.seed(args.seed)


def embed2file(tf_embed,tg_embed,gene_file,tf_path,target_path):
    tf_embed = tf_embed.cpu().detach().numpy()
    tg_embed = tg_embed.cpu().detach().numpy()

    gene_set = pd.read_csv(gene_file, index_col=0)

    tf_embed = pd.DataFrame(tf_embed,index=gene_set['Gene'].values)
    tg_embed = pd.DataFrame(tg_embed, index=gene_set['Gene'].values)

    tf_embed.to_csv(tf_path)
    tg_embed.to_csv(target_path)


# 定义网络类型、数据集和规模
network_types = ['Lofgof', 'Non-Specific', 'Specific', 'STRING']
datasets = ['hESC', 'hHEP', 'mDC', 'mESC', 'mHSC-E', 'mHSC-GM', 'mHSC-L']
scales = ['TFs+500', 'TFs+1000']
# network_types = ['Non-Specific']
# datasets = ['hESC']
# scales = ['TFs+1000']
# 基础路径
BENCHMARK_BASE = r'D:\gakkibot\1.GeneKAN\GeneKAN\Dataset\Benchmark Dataset'
TRAIN_VAL_BASE = r'D:\gakkibot\1.GeneKAN\GeneKAN'

# 存储结果
results = []
result_columns = ['network', 'dataset', 'scale', 'interaction_scale', 'best_epoch', 'AUROC', 'AUPRC', 'AUPRC_norm', 'train_time', 'error']
# 创建结果输出目录
result_dir = 'Results(decoder+ASSA+bia)'
if not os.path.exists(result_dir):
    os.makedirs(result_dir)

# 初始化CSV文件（写入表头）
output_file = os.path.join(result_dir, 'training_results.csv')
results_df_init = pd.DataFrame(columns=result_columns)
results_df_init.to_csv(output_file, index=False)


def train_and_evaluate(network_type, dataset, scale, interaction_scale=0.1):
    """
    训练和评估单个数据集
    返回 (AUROC, AUPRC, AUPRC_norm, train_time, error_msg)
    """
    try:
        start_time = time.time()
        
        # 构建文件路径
        # 数据文件路径
        data_dir = os.path.join(BENCHMARK_BASE, f"{network_type} Dataset", dataset, scale)
        exp_file = os.path.join(data_dir, 'BL--ExpressionData.csv')
        tf_file = os.path.join(data_dir, 'TF.csv')
        target_file = os.path.join(data_dir, 'Target.csv')
        
        # 训练数据路径 - 根据scale调整文件夹名称
        # 假设格式为 "hESC 500" 或 "hESC 1000"
        if 'TFs+500' in scale:
            train_val_dir = os.path.join(TRAIN_VAL_BASE, network_type, f'{dataset} 500')
        else:  # TFs+1000
            train_val_dir = os.path.join(TRAIN_VAL_BASE, network_type, f'{dataset} 1000')
        
        train_file = os.path.join(train_val_dir, 'Train_set.csv')
        val_file = os.path.join(train_val_dir, 'Validation_set.csv')
        test_file = os.path.join(train_val_dir, 'Test_set.csv')
        
        # 检查文件是否存在
        for f in [exp_file, tf_file, target_file, train_file, val_file, test_file]:
            if not os.path.exists(f):
                return None, None, None, 0, -1, f"文件不存在: {f}"
        
        # 加载数据
        data_input = pd.read_csv(exp_file, index_col=0)
        loader = load_data(data_input)
        feature = loader.exp_data()
        tf = pd.read_csv(tf_file, index_col=0)['index'].values.astype(np.int64)
        target = pd.read_csv(target_file, index_col=0)['index'].values.astype(np.int64)
        feature = torch.from_numpy(feature)
        tf = torch.from_numpy(tf)
        
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        data_feature = feature.to(device)
        tf = tf.to(device)
        
        train_data = pd.read_csv(train_file, index_col=0).values
        validation_data = pd.read_csv(val_file, index_col=0).values
        test_data = pd.read_csv(test_file, index_col=0).values
        
        train_load = scRNADataset(train_data, feature.shape[0], flag=args.flag)
        adj = train_load.Adj_Generate(tf, loop=args.loop)
        adj = adj2saprse_tensor(adj)
        
        train_data = torch.from_numpy(train_data)
        val_data = torch.from_numpy(validation_data)
        test_data = torch.from_numpy(test_data)
        
        model = GENELink(input_dim=feature.size()[1],
                        hidden1_dim=args.hidden_dim[0],
                        hidden2_dim=args.hidden_dim[1],
                        hidden3_dim=args.hidden_dim[2],
                        output_dim=args.output_dim,
                        num_head1=args.num_head[0],
                        num_head2=args.num_head[1],
                        alpha=args.alpha,
                        device=device,
                        type=args.Type,
                        reduction=args.reduction,
                        interaction_scale=interaction_scale
                        )
        
        adj = adj.to(device)
        model = model.to(device)
        train_data = train_data.to(device)
        validation_data = val_data.to(device)
        test_data = test_data.to(device)
        
        optimizer = Adam(model.parameters(), lr=args.lr)
        scheduler = StepLR(optimizer, step_size=1, gamma=0.99)
        
        # 创建模型保存目录
        model_path = f'model/{network_type}/{dataset}/{scale}/'
        if not os.path.exists(model_path):
            os.makedirs(model_path)
        best_auc = -1.0
        best_aupr = -1.0
        best_aupr_norm = -1.0
        best_epoch = -1
        best_state_dict = None
        # 训练
        for epoch in range(args.epochs):
            running_loss = 0.0
            
            for train_x, train_y in DataLoader(train_load, batch_size=args.batch_size, shuffle=True):
                model.train()
                optimizer.zero_grad()
                
                if args.flag:
                    train_y = train_y.to(device)
                else:
                    train_y = train_y.to(device).view(-1, 1)
                
                pred = model(data_feature, adj, train_x)
                
                if args.flag:
                    pred = torch.softmax(pred, dim=1)
                else:
                    pred = torch.sigmoid(pred)
                
                loss_BCE = F.binary_cross_entropy(pred, train_y)
                loss_BCE.backward()
                optimizer.step()
                scheduler.step()
                
                running_loss += loss_BCE.item()
            
            model.eval()
            score = model(data_feature, adj, validation_data)
            if args.flag:
                score = torch.softmax(score, dim=1)
            else:
                score = torch.sigmoid(score)
            
            AUC, AUPR, AUPR_norm = Evaluation(y_pred=score, y_true=validation_data[:, -1], flag=args.flag)
            if AUPR > best_aupr:
                best_auc = AUC
                best_aupr = AUPR
                best_aupr_norm = AUPR_norm
                best_epoch = epoch + 1
                best_state_dict = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                }
            
            print(f'[{network_type}/{dataset}/{scale}/inter_scale={interaction_scale:.3f}] Epoch:{epoch + 1} - '
                f'train loss:{running_loss:.4f} - '
                f'AUC:{AUC:.3f} - AUPR:{AUPR:.3f} - '
                f'BestEpoch:{best_epoch} - BestAUPR:{best_aupr:.3f}')
        
        # 保存模型
        model_file = os.path.join(model_path, 'model.pkl')

        if best_state_dict is not None:
            torch.save(best_state_dict, model_file)
            model.load_state_dict({
                k: v.to(device)
                for k, v in best_state_dict.items()
            })
            # 加载最好model后，在TEST集上评估，不是validation集！
            model.eval()
            score = model(data_feature, adj, test_data)
            if args.flag:
                score = torch.softmax(score, dim=1)
            else:
                score = torch.sigmoid(score)
            
            AUC, AUPR, AUPR_norm = Evaluation(
                y_pred=score,
                y_true=test_data[:, -1],
                flag=args.flag
            )
        else:
            torch.save(model.state_dict(), model_file)

            model.eval()
            score = model(data_feature, adj, test_data)
            if args.flag:
                score = torch.softmax(score, dim=1)
            else:
                score = torch.sigmoid(score)

            AUC, AUPR, AUPR_norm = Evaluation(
                y_pred=score,
                y_true=test_data[:, -1],
                flag=args.flag
            )

        print(f'Best validation epoch: Epoch:{best_epoch} - '
            f'Best validation AUPR:{best_aupr:.3f}')
        print(f'Test result (真实泛化性能) [inter_scale={interaction_scale:.3f}]: Epoch:{best_epoch} - '
            f'Test AUC:{AUC:.3f} - Test AUPR:{AUPR:.3f}')
        
        # 获取embedding并保存
        tf_embed_path = os.path.join(result_dir, f'{network_type}_{dataset}_{scale}_inter_{interaction_scale:.3f}_tf_embed.csv')
        target_embed_path = os.path.join(result_dir, f'{network_type}_{dataset}_{scale}_inter_{interaction_scale:.3f}_target_embed.csv')
        tf_embed, target_embed = model.get_embedding()
        embed2file(tf_embed, target_embed, target_file, tf_embed_path, target_embed_path)
        
        train_time = time.time() - start_time
        
        return AUC, AUPR, AUPR_norm, train_time, best_epoch, None
        
    except Exception as e:
        error_msg = f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}"
        print(f"ERROR [{network_type}/{dataset}/{scale}/inter_scale={interaction_scale:.3f}]: {error_msg}")
        return None, None, None, 0, -1, error_msg


# 主循环：遍历所有数据集组合
print("=" * 80)
print("开始批量训练和评估")
print("=" * 80)

# 定义interaction_scale搜索范围
if args.hyperparameter_search:
    interaction_scales = [0.01, 0.05, 0.1, 0.2, 0.5]
else:
    interaction_scales = [args.interaction_scale]

for network_type in network_types:
    for dataset in datasets:
        for scale in scales:
            for interaction_scale in interaction_scales:
                # 特殊处理：interaction_scale=0.1 时，只跑 Specific 的部分数据集和 STRING 全部
                if interaction_scale == 0.1:
                    # Specific 只跑 'mHSC-E', 'mHSC-GM', 'mHSC-L'
                    if network_type == 'Specific':
                        if dataset not in ['mHSC-E', 'mHSC-GM', 'mHSC-L']:
                            continue
                    # 其他网络类型（除了STRING）在 interaction_scale=0.1 时跳过
                    elif network_type != 'STRING':
                        continue
                
                print(f"\n处理: {network_type} - {dataset} - {scale} - interaction_scale={interaction_scale:.3f}")
                
                AUC, AUPR, AUPR_norm, train_time, best_epoch, error = train_and_evaluate(
                    network_type, dataset, scale, interaction_scale
                )
                
                # 记录结果
                result_row = {
                    'network': network_type,
                    'dataset': dataset,
                    'scale': scale,
                    'interaction_scale': interaction_scale,
                    'best_epoch': best_epoch if best_epoch != -1 else 'N/A',
                    'AUROC': AUC if AUC is not None else 'N/A',
                    'AUPRC': AUPR if AUPR is not None else 'N/A',
                    'AUPRC_norm': AUPR_norm if AUPR_norm is not None else 'N/A',
                    'train_time': f"{train_time:.2f}s" if train_time > 0 else 'N/A',
                    'error': error if error else 'Success'
                }
                results.append(result_row)
                
                # 立即将这条结果写入CSV（追加模式）
                result_row_df = pd.DataFrame([result_row], columns=result_columns)
                result_row_df.to_csv(output_file, index=False, mode='a', header=False)
                print(f"✓ 结果已保存到 {output_file}")

print("\n" + "=" * 80)
print(f"所有训练完成！结果已保存到: {output_file}")
print("=" * 80)
print("\n结果摘要:")

# 从CSV文件读取结果进行分析
results_df = pd.read_csv(output_file)
print(results_df.to_string())

# 生成interaction_scale最优值分析
print("\n" + "=" * 80)
print("Interaction_scale 超参数搜索结果分析")
print("=" * 80)
results_df_numeric = results_df.copy()
results_df_numeric['AUPRC'] = pd.to_numeric(results_df_numeric['AUPRC'], errors='coerce')
results_df_numeric['AUROC'] = pd.to_numeric(results_df_numeric['AUROC'], errors='coerce')

for network_type in network_types:
    for dataset in datasets:
        for scale in scales:
            subset = results_df_numeric[
                (results_df_numeric['network'] == network_type) &
                (results_df_numeric['dataset'] == dataset) &
                (results_df_numeric['scale'] == scale)
            ]
            if not subset.empty:
                best_row = subset.loc[subset['AUPRC'].idxmax()]
                print(f"\n{network_type} - {dataset} - {scale}:")
                print(f"  最优 interaction_scale: {best_row['interaction_scale']:.3f}")
                print(f"  最优 AUROC: {best_row['AUROC']:.4f}")
                print(f"  最优 AUPRC: {best_row['AUPRC']:.4f}")

# 全局最优interaction_scale分析
print("\n" + "=" * 80)
print("全局最优 Interaction_scale 选择")
print("=" * 80)

# 计算每个interaction_scale的平均AUROC和AUPRC
if args.hyperparameter_search:
    interaction_scales_analysis = [0.01, 0.05, 0.1,0.2, 0.5]
else:
    interaction_scales_analysis = [args.interaction_scale]

scale_metrics = []

for inter_scale in interaction_scales_analysis:
    scale_subset = results_df_numeric[results_df_numeric['interaction_scale'] == inter_scale]
    
    # 排除出错的行（error != 'Success'）
    scale_subset = scale_subset[scale_subset['error'] == 'Success']
    
    if not scale_subset.empty:
        avg_auroc = scale_subset['AUROC'].mean()
        avg_auprc = scale_subset['AUPRC'].mean()
        
        # 计算标准差
        std_auroc = scale_subset['AUROC'].std()
        std_auprc = scale_subset['AUPRC'].std()
        
        scale_metrics.append({
            'interaction_scale': inter_scale,
            'avg_auroc': avg_auroc,
            'avg_auprc': avg_auprc,
            'std_auroc': std_auroc,
            'std_auprc': std_auprc,
            'num_datasets': len(scale_subset)
        })

# 找出最优的interaction_scale（基于平均AUPRC）
if scale_metrics:
    best_scale_metrics = max(scale_metrics, key=lambda x: x['avg_auprc'])
    
    print("\n各 interaction_scale 的全数据集平均性能:")
    print("-" * 80)
    for metrics in sorted(scale_metrics, key=lambda x: x['interaction_scale']):
        print(f"\ninteraction_scale = {metrics['interaction_scale']:.3f}:")
        print(f"  平均 AUROC: {metrics['avg_auroc']:.4f} ± {metrics['std_auroc']:.4f}")
        print(f"  平均 AUPRC: {metrics['avg_auprc']:.4f} ± {metrics['std_auprc']:.4f}")
        print(f"  数据集数量: {metrics['num_datasets']}")
    
    print("\n" + "=" * 80)
    print("✓ 最优 interaction_scale:")
    print("=" * 80)
    print(f"interaction_scale = {best_scale_metrics['interaction_scale']:.3f}")
    print(f"平均 AUROC: {best_scale_metrics['avg_auroc']:.4f} ± {best_scale_metrics['std_auroc']:.4f}")
    print(f"平均 AUPRC: {best_scale_metrics['avg_auprc']:.4f} ± {best_scale_metrics['std_auprc']:.4f}")
    print(f"基于 {best_scale_metrics['num_datasets']} 个数据集的结果")
else:
    print("无有效的结果数据")