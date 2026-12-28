# 空间特异性 GRN 模型改造技术决策报告

## 0. 文档状态

- 阶段：只读审计与技术决策
- 代码状态：尚未修改现有模型代码
- 训练状态：尚未运行空间模型训练
- 数据状态：已检查 SVGRN 官方 example_data；约 500 个空间位置的完整数据尚未在当前工作区确认
- 主线：B，全局 GENELink + 空间条件模块
- 消融：A，逐 spot 监督式空间模型
- 后续扩展：C，表达重建/空间一致性/稀疏弱监督
- 排除：D，直接复用 SVGRN CVAE 两阶段结构

## 1. 决策摘要

本项目不复现 SVGRN 的 CVAE 结构，而是在现有 GENELink + IBAM + AMBM 代码基础上，增加一个轻量级 Spatial-Conditioned Regulatory Module，简称 SCRM。

主模型采用方案 B：

```text
全局基因图编码
→ TF/Target 双塔 embedding
→ AMBM 全局边表示
→ spot 空间上下文条件化
→ 输出逐 spot TF-target 分数
```

主线训练不使用逐 spot GRN 真值作为直接 BCE 监督。逐 spot 真值只用于官方协议评价。为保留现有 GENELink 的可训练性，第一版主线使用全局边先验/全局监督和空间条件边调整；如果数据无法提供可用的全局训练标签，则暂停模型改造，先解决训练目标适配问题。

方案 A 作为监督上限消融：将训练样本扩展为 `spot, TF, Target, Label`，使用逐 spot BCE，但在报告中明确其监督信息强于 SVGRN，不能冒充公平的无监督复现。

方案 C 作为后续扩展：加入表达重建、空间一致性和稀疏约束，但不在第一版 MVP 中实现。

## 2. 审计依据

### 2.1 现有 GENELink 代码

- [`main.py`](../main.py)：当前全局训练、验证、测试入口
- [`model.py`](../model.py)：GENELink 编码器、TF/Target 双塔和解码器
- [`utils.py`](../utils.py)：表达预处理、全局边数据集和普通 AUROC/AUPRC
- [`QA.py`](../QA.py)：IBAM 风格图注意力层
- [`adaptive.py`](../adaptive.py)：AdaptiveEdgeDecoder 和 embedding 结构特征
- [`Train_Test_Split.py`](../Train_Test_Split.py)：当前按全局边划分的旧任务数据处理

### 2.2 SVGRN 代码和数据

- [`SVGRN-main/eval.py`](../SVGRN-main/eval.py)：官方逐 cell EPR、AUPRC Ratio 和 AUROC
- [`SVGRN-main/README.md`](../SVGRN-main/README.md)：输入格式、两阶段流程和数据说明
- [`SVGRN-main/in_sim/example_data/expression_loc_cluster_wlayout.csv`](../SVGRN-main/in_sim/example_data/expression_loc_cluster_wlayout.csv)：示例表达、坐标和 ClusterID
- [`SVGRN-main/in_sim/example_data/TF_list.txt`](../SVGRN-main/in_sim/example_data/TF_list.txt)：TF 列表
- [`SVGRN-main/in_sim/example_data/cell_specific_GRN/`](../SVGRN-main/in_sim/example_data/cell_specific_GRN/)：逐 cell GRN 真值
- [`SVGRN-main/in_sim/example_data/allcells_GRN.csv`](../SVGRN-main/in_sim/example_data/allcells_GRN.csv)：全局平均 GRN
- [`SVGRN-main/src/SVGRN_allcell.py`](../SVGRN-main/src/SVGRN_allcell.py)：Stage 1 全局表达重建
- [`SVGRN-main/src/SVGRN_singlecell.py`](../SVGRN-main/src/SVGRN_singlecell.py)：Stage 2 逐 cell RBF 加权优化
- [`SVGRN-main/src/Con_Model_newED.py`](../SVGRN-main/src/Con_Model_newED.py)：CVAE、重建损失、KL 损失和稀疏约束

## 3. 当前模型接口结论

### 3.1 当前输入

当前 [`GENELink.forward()`](../model.py:147) 接受：

```text
x：G × F 的基因节点特征
adj：G × G 的基因邻接矩阵
train_sample：E × 3 或 E × 2 的 TF-target 候选边
```

在旧数据管线中，表达矩阵通过 [`load_data.exp_data()`](../utils.py:82) 变为基因节点特征。节点是基因，特征维度通常是样本或细胞数量。

### 3.2 当前编码器

[`GENELink.encode()`](../model.py:79) 使用两层 [`AttentionLayer`](../QA.py:6)：

- 第一层多头注意力；
- 第二层多头注意力；
- 输出全局基因 embedding。

当前 IBAM 不包含空间位置维度。

### 3.3 当前解码器

TF 和 Target 分别经过双塔映射，随后由 [`AdaptiveEdgeDecoder`](../adaptive.py:8) 对候选边输出一个全局标量。

当前输出是：

```text
score[edge]
```

目标输出必须扩展为：

```text
score[spot, edge]
```

再按照统一的 TF 和基因索引转换为：

```text
A_pred[spot, TF, Target]
```

不建议在 GPU 中一次性维护完整的 `N × G × G` 张量，优先维护 `N × E` 候选边分数，并在 CPU 或分块阶段转换。

## 4. 数据审计结论

### 4.1 当前官方示例规模

当前 `example_data` 包含：

```text
空间位置：10
基因：110
TF：6
坐标：x、y
逐位置真值：10 个 cell_specific_GRN 文件
```

用户建议的约 500 个空间位置完整数据当前尚未确认存在，因此 10 个 cell 的示例只能用于：

1. 数据格式验证；
2. 索引对齐验证；
3. 一次前向传播；
4. 小规模训练冒烟测试；
5. 评价实现验证。

不能将 10 个 cell 的结果宣称为稳定的空间泛化结论。

### 4.2 真值格式

每个逐位置真值文件是：

```text
Target × TF
```

当前示例是 `110 × 6`，非零值代表该位置存在该调控关系。

评价矩阵必须转换为：

```text
TF × Target
```

并使用 0-based 张量索引。原始 SVGRN 基因编号是 1-based，转换时必须执行减 1。

### 4.3 全局真值

[`allcells_GRN.csv`](../SVGRN-main/in_sim/example_data/allcells_GRN.csv) 是逐位置 GRN 的平均矩阵，不能冒充逐位置真值。它可以作为全局网络先验或全局监督标签，但必须在实验报告中明确其来源。

### 4.4 ClusterID

`ClusterID` 是数据准备脚本根据 GRN 聚类生成的附加列，不应作为 SCRM 输入，也不应被当作空间 GRN 标签。

## 5. 官方评价协议

### 5.1 候选边掩码

[`get_evaluation_matrix()`](../SVGRN-main/eval.py:11) 只评价 TF 到所有基因的候选边：

```text
Evaluate_Mask[TF, gene] = 1
```

所有方法必须统一：

- TF 集合；
- gene 集合；
- TF-target 候选边；
- 自调控边处理方式；
- spot 集合。

不能为了降低显存而修改评价候选边集合。

### 5.2 EPR

[`evaluate()`](../SVGRN-main/eval.py:193) 对每个 spot：

1. 应用 TF-only mask；
2. 按预测分数绝对值排序；
3. 取前 `num_truth_edges` 条边；
4. 计算 TP；
5. 计算 EP rate 和 EPR。

官方定义为：

```text
EP_rate = TP / num_truth_edges
EPR = TP / (num_truth_edges² / num_evaluated_edges)
```

最终先逐 spot 计算，再对 spot 结果求算术平均。

### 5.3 AUPRC Ratio

[`get_AUPRC_AUROC()`](../SVGRN-main/eval.py:228) 的定义为：

```text
AUPRC_Ratio = AUPRC / prevalence
prevalence = positive_edges / evaluated_candidate_edges
```

当前项目的 [`Evaluation()`](../utils.py:105) 中的 `AUPRC_norm` 不能直接替代该指标。

## 6. 主模型 B：全局 GENELink + SCRM

### 6.1 设计目标

同一条 TF-target 边在不同 spot 具有不同分数，同时保留当前 GENELink 的主要结构。

目标形式：

```text
global_score(tf, target)
+ spatial_adjustment(spot, tf, target)
= spot_score(spot, tf, target)
```

### 6.2 空间上下文

新增空间预处理流程：

1. 读取表达矩阵和坐标；
2. 将坐标归一化到稳定数值范围；
3. 构建空间 KNN；
4. 根据距离计算 RBF 权重；
5. 对邻域表达做加权聚合；
6. 得到每个 spot 的低维 context。

第一版不使用 ClusterID。

### 6.3 SCRM 结构

SCRM 保持轻量，仅包含：

1. 一个 spot context 投影层；
2. 一个共享边条件化层；
3. 一个可控的空间调整输出；
4. 可选的零初始化或小尺度残差门。

建议初始输出为：

```text
adjustment = edge_mlp(global_edge_feature, spot_context)
```

并使用小尺度残差控制空间分支初始影响，避免模型初期完全破坏全局模型。

### 6.4 参数共享

所有 spot 共享：

- IBAM 参数；
- TF/Target 双塔参数；
- AMBM 参数；
- SCRM 参数。

spot 差异只来自：

- 该 spot 的表达上下文；
- 该 spot 的空间坐标或邻域聚合结果。

这与 SVGRN 为每个 spot 单独优化完整 `adj_A` 不同，但显著降低计算成本。

## 7. 主线 B 的训练目标

主线 B 不将逐 spot GRN 真值作为直接训练标签。

第一版训练目标分两种数据条件：

### 情况 B1：存在全局网络标签

使用全局 TF-target 关系作为主监督：

```text
L_global = BCE(global_score, global_label)
```

空间分支通过空间表达上下文产生 spot-specific score。逐 spot 真值只用于最终评价。

### 情况 B2：只有逐 spot 真值，没有独立全局标签

不应直接把逐 spot 真值平均后作为正式全局标签而不说明。此时应先执行方案 C 的最小表达重建适配，或者暂停主线训练，避免制造不透明标签。

### 训练协议

必须保存：

- 全局标签来源；
- 是否使用逐 spot 标签；
- 训练 spot、验证 spot、测试 spot 列表；
- 是否使用测试 spot 的无标签表达；
- 表达标准化统计量的拟合范围；
- 每个实验的候选边集合。

## 8. 方案 A：逐 spot 监督消融

方案 A 使用：

```text
(spot, TF, Target, Label)
```

目标为：

```text
L_spot = BCE(score[spot, edge], label[spot, edge])
```

其定位是：

- 监督上限；
- 验证 SCRM 是否能够利用 spot 条件；
- 与主线 B 使用相同测试 spot、候选边和官方评价；
- 明确标注为强监督实验。

方案 A 不能与 SVGRN 的无监督训练结果直接作为完全公平的主比较。

## 9. 方案 C：后续弱监督扩展

方案 C 仅在主线 B 完成后考虑。

候选目标为：

```text
L_C = L_expression_reconstruction
    + lambda_spatial × L_spatial_consistency
    + lambda_sparse × L_sparse
```

### 表达重建

增加轻量目标基因重建头，将 TF/Target 关系分数和 spot context 映射到目标表达。

### 空间一致性

相邻 spot 的空间调整在平滑正则下保持相近，但应避免过度平滑真实边界。

### 稀疏性

对空间边调整施加 L1 或近似稀疏约束，避免每条边都产生无差别空间偏移。

方案 C 不复用 SVGRN 的 CVAE 和矩阵求逆，只借鉴其“表达重建而非 GRN 标签直接监督”的任务思想。

## 10. 对比模型和公平性

### 主比较

优先比较：

1. 本项目主线 B；
2. 本项目方案 A；
3. SVGRN 官方结果或本机复现结果；
4. CeSpGRN 官方结果或本机结果。

### 结果来源标注

每个结果必须标注为：

- 本机实际运行；
- 官方公开结果；
- 代码级验证；
- 尚未验证。

不能把论文报告结果写成当前环境复现结果。

### SpaGRN、locCSN 和 GRNBoost2

只有在确认其输出可以转换为逐 spot TF-target 边评分后才纳入主表。regulon 活性分数不能直接与逐 spot TF-target 边评分混合评价。

## 11. 运行和显存策略

### 预测张量

不保存完整 GPU 张量：

```text
N × G × G
```

优先按候选边分块：

```text
N_batch × E
```

逐块转移到 CPU 保存。

### 图编码器

IBAM 的注意力包含 `G × G` 稠密结构。第一阶段优先使用官方 110 基因示例验证；扩大基因数量前检查峰值显存。

### 推理

后续实现必须使用无梯度推理，并修复当前函数式 dropout 在评估模式下可能仍启用的问题。旧的 [`main.py`](../main.py) 不是空间实验入口，不直接复用其批量路径。

## 12. 计划新增和修改文件

### 优先新增

- [`spatial_preprocess.py`](../spatial_preprocess.py)：表达、坐标、TF、真值和索引对齐
- [`spatial_context.py`](../spatial_context.py)：KNN/RBF 邻域上下文
- [`spatial_evaluation.py`](../spatial_evaluation.py)：官方 EPR、AUPRC Ratio、AUROC 适配
- `spatial_train.py`：独立训练、验证、测试、日志和显存记录

### 允许最小修改

- [`model.py`](../model.py)：增加可选空间 context 和逐 spot 边评分接口
- [`main.py`](../main.py)：原则上不重构旧入口，必要时仅增加独立调用参数
- [`utils.py`](../utils.py)：仅在需要复用数据或评价接口时增加兼容函数

### 原则上不修改

- [`QA.py`](../QA.py)
- [`adaptive.py`](../adaptive.py)
- 原始全局任务输出
- 原始 benchmark 数据和标签

如果必须修改 [`adaptive.py`](../adaptive.py)，应先证明现有 AMBM 无法接收空间条件；优先使用外部 SCRM 包装，不改写 AMBM 内部。

## 13. 泄露控制

必须遵守：

1. 测试 spot 的逐 spot GRN 真值只用于最终评价；
2. 测试 spot 真值不能构建训练邻接矩阵；
3. 不将不同 spot 的真值简单合并成逐 spot 训练标签；
4. 不将 ClusterID 作为 GRN 监督；
5. 明确 transductive 或 inductive 设置；
6. 如果使用全部 spot 的无标签表达构建空间上下文，必须标记为 transductive；
7. inductive 实验中标准化参数只能由训练 spot 拟合；
8. 所有方法使用完全相同的测试 spot、TF 集合、Target 集合和候选边。

## 14. 风险与替代方案

### 风险一：只有 10 个官方示例 spot

替代方案：将其定位为 smoke test；等待完整模拟规模后再报告稳定指标。

### 风险二：全局标签不能代表空间特异性真值

替代方案：保留主线 B 作为空间条件推断实验，同时增加方案 A 监督上限，并在讨论中明确监督差异。

### 风险三：空间分支只学习共表达

替代方案：后续引入方案 C 的表达重建、稀疏和空间一致性约束；真实数据只做生物学一致性展示，不宣称因果验证。

### 风险四：候选边方向错误

替代方案：在正式训练前执行一个固定的 1-based/0-based、Target/TF 转置单元测试，并用已知非零边检查评价方向。

### 风险五：12GB 显存不足

替代方案：减小 spot batch、分块候选边、CPU 保存、关闭梯度、避免完整三维预测张量。

## 15. 验证门槛

代码实现前必须满足：

1. 能加载官方示例；
2. 基因顺序、TF 索引和逐 spot 真值全部对齐；
3. 能完成一次模型前向传播；
4. 输出形状为 `spot × candidate_edge`；
5. 能无损转换为 `[spot, TF, Target]`；
6. 能复算官方 EPR 和 AUPRC Ratio；
7. 能区分全局真值与逐 spot 真值；
8. 能记录训练、验证、测试 spot；
9. 能记录峰值显存和运行时间；
10. 在上述门槛通过前，不扩展真实数据和复杂消融。

## 16. 结论

最终采用以下研究路线：

```text
B：全局 GENELink + SCRM 作为主线
A：逐 spot 监督 BCE 作为强监督消融
C：表达重建/空间一致性/稀疏作为后续弱监督扩展
D：直接复用 SVGRN CVAE 两阶段结构，排除
```

该路线满足：

- 独立研究任务；
- 最小必要修改；
- 保留 IBAM、TF/Target 双塔和 AMBM；
- 不引入大型预训练模型；
- 不重构完整 CVAE；
- 适配 12GB 显存的分块实现；
- 使用官方逐 spot EPR 和 AUPRC Ratio；
- 明确区分监督信息和结果来源。

下一阶段应在不修改原始全局实验的前提下，实现数据对齐、空间上下文、逐 spot 输出和官方评价适配，然后进行一次官方示例数据的真实训练冒烟测试。
