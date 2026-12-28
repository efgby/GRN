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
result_columns = ['network', 'dataset', 'scale', 'best_epoch', 'AUROC', 'AUPRC', 'AUPRC_norm', 'train_time', 'error']
# 创建结果输出目录
result_dir = 'Results(decoder+ASSA+bia)'
if not os.path.exists(result_dir):
    os.makedirs(result_dir)


def train_and_evaluate(network_type, dataset, scale):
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
                        reduction=args.reduction  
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
            
            print(f'[{network_type}/{dataset}/{scale}] Epoch:{epoch + 1} - '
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
        print(f'Test result (真实泛化性能): Epoch:{best_epoch} - '
            f'Test AUC:{AUC:.3f} - Test AUPR:{AUPR:.3f}')
        
        # 获取embedding并保存
        tf_embed_path = os.path.join(result_dir, f'{network_type}_{dataset}_{scale}_tf_embed.csv')
        target_embed_path = os.path.join(result_dir, f'{network_type}_{dataset}_{scale}_target_embed.csv')
        tf_embed, target_embed = model.get_embedding()
        embed2file(tf_embed, target_embed, target_file, tf_embed_path, target_embed_path)
        
        train_time = time.time() - start_time
        
        return AUC, AUPR, AUPR_norm, train_time, best_epoch, None
        
    except Exception as e:
        error_msg = f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}"
        print(f"ERROR [{network_type}/{dataset}/{scale}]: {error_msg}")
        return None, None, None, 0, -1, error_msg


# 主循环：遍历所有数据集组合
print("=" * 80)
print("开始批量训练和评估")
print("=" * 80)

for network_type in network_types:
    for dataset in datasets:
        for scale in scales:
            print(f"\n处理: {network_type} - {dataset} - {scale}")
            
            AUC, AUPR, AUPR_norm, train_time, best_epoch, error = train_and_evaluate(network_type, dataset, scale)
            
            # 记录结果
            result_row = {
                'network': network_type,
                'dataset': dataset,
                'scale': scale,
                'best_epoch': best_epoch if best_epoch != -1 else 'N/A',
                'AUROC': AUC if AUC is not None else 'N/A',
                'AUPRC': AUPR if AUPR is not None else 'N/A',
                'AUPRC_norm': AUPR_norm if AUPR_norm is not None else 'N/A',
                'train_time': f"{train_time:.2f}s" if train_time > 0 else 'N/A',
                'error': error if error else 'Success'
            }
            results.append(result_row)

# 保存结果到CSV
results_df = pd.DataFrame(results, columns=result_columns)
output_file = os.path.join(result_dir, 'training_results.csv')
results_df.to_csv(output_file, index=False)

print("\n" + "=" * 80)
print(f"所有训练完成！结果已保存到: {output_file}")
print("=" * 80)
print("\n结果摘要:")
print(results_df.to_string())

























