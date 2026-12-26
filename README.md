# ESOL Neighborhoods · 水溶解度预测中的骨架去重近邻

在相似度最高的五个训练分子中，同一骨架可能占多个位置。如果每个骨架只保留一个代表，用这些邻居的误差校正水溶解度预测，结果会更好吗？

我们固定线性模型、指纹、相似度权重和收缩系数，只改变邻居名单。**随机划分时，骨架去重使误差增加。按骨架划分时，分子等权的平均误差略有下降，但这一收益集中在最大骨架组。** 当每种骨架获得相同的权重时，结果又转向普通近邻。

本项目的应用创新在于把普通近邻和骨架去重近邻放进同一套折外残差校正实验，用配对误差、骨架贡献分解、标签置换与删除大组后重拟合来解释排名变化。近邻误差校正、骨架分析和分块归并均有文献依据。本项目不主张首创这些方法。

## 快速复算

若已安装 [uv](https://docs.astral.sh/uv/)，可用以下命令直接运行。首次运行需要联网安装依赖并获取数据。

~~~bash
uv run --python 3.12 --with-requirements requirements.txt reproduce.py
~~~


参考环境为 64 位 Python 3.12.15、NumPy 2.5.5、pandas 3.1.2、scikit-learn 1.10.0、RDKit 2026.09.3、Matplotlib 3.11.2 和 Pillow 13.0.0。直接依赖见 `requirements.txt`，其中 RDKit 使用包管理器的版本写法。参考环境中 SciPy 为 1.18.1，由 scikit-learn 引入。

在项目根目录打开终端。Windows PowerShell 可运行以下命令。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe reproduce.py
```

Linux 或 macOS 可运行以下命令。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce.py
```

入口依次执行以下六步。也可以在同一 Python 环境内逐行运行。

```bash
python run.py
python control.py
python stress.py
python stream_topk.py demo
python validate.py
python figures.py
```

入口最后会比较关键数值，绝对容差为 `1e-7`，并检查两张图能否通过文件校验。成功时打印 `PASS`，子程序或校验失败时退出码非零。请保留 Python 默认的断言检查。重新运行会覆盖 `results/` 中的同名文件。`reference/` 保存汇总表和图供对照，不参与运算。

## 数据和使用范围

程序首次运行会从 [DeepChem 数据存储](https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv) 下载 `delaney-processed.csv`。离线运行可提前将同一文件原样放到 `data/delaney-processed.csv`。程序核对原始字节的 SHA-256，即使仅改变换行符也会拒绝读取。若校验失败，请核对来源、文件版本和下载是否完整。

```text
8c06a76f0c6487d29ab0f903e6a7a7139f189ab3c1178f159c8be8964602f189
```

- 仅读取 `smiles` 和实测列 `measured log solubility in mols per litre`。目标为摩尔浓度的常用对数 logS，数据表自带的 ESOL 预测列不作输入。
- 对 1,128 行 SMILES 做保留立体信息的规范化，按规范字符串合并为 1,117 个结构。11 组重复，其中 6 组的实测值有差异，逐组取 logS 算术平均。保留原始测量范围便于核查。
- 用 RDKit 计算不带手性的 Murcko 骨架。为避免把所有空骨架合并成一个大组，排除 316 个空骨架结构。分析纳入 801 个有环分子、268 种骨架，其中 197 种只有一个分子。最大组为苯环骨架 `c1ccccc1`，共 253 个分子。结论范围限于此子集。
- [MIT 许可证](LICENSE)适用于本项目原创软件及配套文档。第三方数据、论文和依赖各自保留原有权利。公开下载不代表源数据获 MIT 授权。包内不附原始 CSV 或逐分子标签表，若再分发数据，请核对来源方的使用条件。

## 如何比较

1. 每个种子（2026 至 2030）产生五折。骨架划分先分配最大组，打乱其余骨架后逐组放入当前样本数最少的折。随机划分打乱这组折号，两种划分的各折样本数逐一相等。所有模型在同一划分内共用折号，骨架划分的训练集与测试集没有共同骨架。
2. 每折仅在训练集拟合带截距的普通最小二乘回归。特征为 RDKit 的 MolLogP、分子量、可旋转键数和芳香原子占重原子比例。基线沿用 ESOL 的特征思路，各折自行估计系数。
3. 训练分子 i 的留一残差为 `r_i = (y_i − ŷ_i) / (1 − h_ii)`，其中 `h_ii` 是帽子矩阵的对角元。此处逐个留出训练分子，外层测试分子的标签只用于评价。独立核验脚本会实际删除邻居再拟合。
4. 用半径 2、2,048 位、不编码手性的 Morgan 二值指纹计算 Tanimoto 相似度。按相似度降序排列，同分时按整数 ID 升序。A 取前 k 个分子，B 依次取每种骨架的首个代表，直至 k 个。主分析取 k = 5，另比较 3 和 9。
5. `c1` 和 `c2` 分别为 A 和 B 的留一残差按相似度加权的均值，权重和为零时取零。`smax` 为最高相似度。主比较 A（`scaled`）与 B（`diverse`）的预测均为基线加 `smax` 乘对应校正量。

| 字段 | 对照模型或校正方式 |
|---|---|
| `base` | 四项描述符的线性回归 |
| `knn` | A 的实测 logS 按相似度加权，最大相似度为零时回到基线 |
| `raw`、`half` | 基线分别加 `c1`、`0.5 × c1` |
| `scaled`、`diverse` | 基线分别加 `smax × c1`、`smax × c2` |
| `consensus` | 两个校正量同号且非零时选绝对值较小者，乘 `smax` 加至基线，其余沿用基线 |
| `rf` | 同四项描述符输入的 200 棵树随机森林 |

## 结果与解释

定义增益 Δ 为 `MAE(A) − MAE(B)`，正值表示骨架去重降低了误差。先将每轮的五折预测合并，每个分子计一次，再对五轮等权平均。下表单位均为 logS，差值按未舍入数值计算。

| 划分 | 线性基线 | A 普通 | B 骨架去重 | 随机森林 | 分子等权 Δ | 骨架等权 Δ | 删除最大组再拟合 Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 随机 | 0.7816 | 0.6163 | 0.6578 | 0.5722 | −0.0415 | −0.0053 | −0.0273 |
| 按骨架 | 0.8181 | 0.7179 | 0.7112 | 0.7165 | +0.0067 | −0.0068 | −0.0018 |

- **谁贡献了平均增益？** 按骨架划分时，最大组占分子数的 31.6%，贡献净增益的 94.6%。其余 548 个分子在原模型下的平均增益为 +0.00053。将最大组从数据中删除后重新分折、训练和预测，增益变为 −0.00175。这两个问题针对不同训练集。
- **调整 k 后方向是否一致？** 当 k 为 3、5、9 时，随机划分的 Δ 依次为 −0.0353、−0.0415、−0.0431，按骨架划分依次为 +0.0045、+0.0067、+0.0077。图中的横线从五轮最小值延伸至最大值。
- **换成随机分组标签会怎样？** 保留外层划分，在各训练折内置换骨架标签 50 次，维持标签频数，用置换后的标签选择 B 的代表。随机和骨架划分的平均 MAE 分别为 0.6197、0.7211。这一对照只检验分组标签改变时的表现。
- **能否推广？** 五轮复用同一批分子，最大组在骨架划分下每次整组留出，五轮并非独立实验。两种方法的小差距不支持普遍优越性结论。尚未做独立数据集或前瞻性验证。

![普通近邻和骨架代表近邻的 MAE 之差，圆点为随机划分，方点为骨架分组](reference/effects.png)

图中圆点代表随机划分，方点代表骨架分组。实心点为均值，空心点为各轮结果。

![编号 518 的两组近邻骨架和校正预测](reference/neighbors.png)

第一轮骨架分组中，编号 518 的普通近邻 A 均为联苯骨架，B 改用五种不同骨架的代表。每行右端为相应的校正预测值。图中绘制的是骨架，编号对应原分子。

## 复算路径与字段

`split` 取 `random` 或 `scaffold`，`seed` 为随机种子，`fold` 从 1 到 5。`id` 按规范 SMILES 排序、去掉空骨架后从 0 编至 800。下列文件均在 `results/` 中生成。

| 生成步骤 | 文件 | 字段及复算方式 |
|---|---|---|
| `run.py` | `audit.json` | 记录原始行数、规范化及冲突组数、排除数、目标分布、骨架数、软件版本、块大小和数据校验值。 |
| | `molecules.csv` | 每个结构一行。含 `id, smi, y, copies, ymin, ymax, scaffold`，即编号、规范结构、均值、原始记录数、最小值、最大值与骨架。 |
| | `folds.csv` | 每折的 `train, test` 为样本数，`pairs` 为两者乘积，`shared_test` 为训练集中有相同骨架的测试分子数。 |
| | `predictions.csv` | 8,010 条折外预测。含折标识、ID、实测值及各模型预测，`smax,c1,c2` 见上文。`agree` 表示校正量乘积为正，`same` 指训练集存在同骨架，`n_scaf` 为 A 的骨架种数。两路名单 `ordinary_ids, diverse_ids` 按排名以空格分隔。 |
| | `metrics.csv`、`summary.csv` | 前者按划分、轮次和模型计算样本数 `n`、平均绝对误差 `mae` 和均方根误差 `rmse`。后者取五轮指标均值，`lo, hi` 为各轮 MAE 的最小、最大值。 |
| | `macro.csv` | 每轮先求各骨架内的 MAE，再对 268 种骨架等权平均。各模型列为误差。 |
| | `sensitivity.csv` | 在轮次指标上增加 `k` 字段。每个 k 独立计算六种线性基线及残差校正方案的指标。 |
| | `subsets.csv` | 汇集五轮按 `subset` 分组，`n` 为记录数，`ids` 为不同分子数，`mean_s` 为平均最高相似度，`same` 为同骨架覆盖比例。模型列为各组 MAE。各子集可能重叠。 |
| `control.py` | `control.csv` | 每个划分、种子和置换序号 `permutation` 一行，记录使用置换标签的 B 的 MAE。先按置换序号平均五个种子，再汇总 50 个平均值。 |
| `stress.py` | `stress.csv` | 删除最大骨架组后重新计算，按划分和种子给出基线、A、B、共识模型的 MAE。 |
| `stream_topk.py demo` | `stream_check.json` | 记录本机模拟的训练块、相似度对数、发送候选数、归并行数与两路名单完全匹配数。 |
| `figures.py` | `contribution.csv` | 定义单条增益为 A 的绝对误差减 B 的绝对误差。`mean_gain, macro_gain` 分别按分子、骨架等权，`large_gain, other_gain` 对应最大组和其余组的均值。`large_share` 为最大组增益之和 `large_net` 除以总增益 `total_net`。`better, worse, equal` 为 B 有改善、退步、持平的骨架数，持平容差为 1e−12。 |
| | `composition.csv` | 按 `split, n_scaf` 汇总记录数 `size` 与平均增益 `mean`。A 已包含五种骨架时两份名单相同，增益为零。 |
| | `neighbors.png`、`effects.png` | 前者展示 种子为 2026 的一轮骨架划分中 ID 518 的邻居骨架及两种预测值，后者展示不同 k 的逐轮 Δ、均值和范围。 |

`validate.py` 从原 CSV 独立重建分析集，检查 50 折的样本覆盖、对应折大小和骨架隔离。它重算全体线性预测和校正公式，并对每折 ID 最小的三个测试分子重新选择邻居，逐个去掉训练邻居再做最小二乘拟合，共抽查 150 条记录。随机森林列用于复算误差，不在逐邻居重拟合检查内。

## 分块归并验证

`stream_topk.py` 使用标准输入输出，支持 `emit`、`mapper`、`reducer` 和本机 `demo`。在安装了依赖的 POSIX 环境中，可用下列管道演示按键排序和归并。

```bash
python stream_topk.py emit | python stream_topk.py mapper | LC_ALL=C sort | python stream_topk.py reducer
```

每个输入行包括一个至多 128 个分子的训练块及对应折的测试分子，分子记录仅含 ID、SMILES、骨架和折号。Mapper 以查询 ID 为键，只传出两份各至多五名的候选，每名记录相似度、ID 和骨架。Reducer 分别归并两份名单。对于 B，某个骨架代表若未进入本块前五，则该块已有五种不同骨架排名更高。全局合并后这五种骨架各自的最佳代表只会维持或提高排名，所以被舍弃者无法进入全局前五。统一的同分排序保证结论也适用于相似度并列的情况。

对 种子为 2026 的一轮骨架划分，本机演示处理 29 个训练块、502,498 对相似度，Mapper 产生 4,553 行，两路各发送 22,765 个候选。归并得到 801 行，两份名单及次序全部匹配。此处统计逻辑候选条数，未计入输入复制、序列化字节或网络开销。程序仍计算全部相似度，未进行 Hadoop 集群测速。

## 研究依据

1. Delaney JS (2004). [ESOL: Estimating Aqueous Solubility Directly from Molecular Structure](https://doi.org/10.1021/ci034243x). 水溶解度与描述符基线。
2. Bruneau P, McElroy NR (2006). [logD7.4 Modeling Using Bayesian Regularized Neural Networks. Assessment and Correction of the Errors of Prediction](https://doi.org/10.1021/ci0504014). 预测误差校正的先例。
3. Kühne R, Ebert RU, Schüürmann G (2006). [Model Selection Based on Structural Similarity—Method Description and Application to Water Solubility Prediction](https://doi.org/10.1021/ci0503762). 相似分子的误差与溶解度预测。
4. Le Guilloux V 等 (2012). [Mining Collections of Compounds with Screening Assistant 2](https://doi.org/10.1186/1758-2946-4-20). 骨架分析和多样化子集选择。
5. Wu Z 等 (2018). [MoleculeNet: A Benchmark for Molecular Machine Learning](https://doi.org/10.1039/C7SC02664A). 分子性质基准与划分策略。
6. Rogers D, Hahn M (2010). [Extended-Connectivity Fingerprints](https://doi.org/10.1021/ci100050t). 圆形指纹。
7. Bemis GW, Murcko MA (1996). [The Properties of Known Drugs. 1. Molecular Frameworks](https://doi.org/10.1021/jm9602928). 分子骨架定义。
8. Dean J, Ghemawat S (2004). [MapReduce: Simplified Data Processing on Large Clusters](https://www.usenix.org/conference/osdi-04/mapreduce-simplified-data-processing-large-clusters). OSDI, 137–150. 按键分组与归并的计算框架。

9. LeVeque RJ (2002). [High-Resolution Methods](https://doi.org/10.1017/CBO9780511791253.007). 两个校正量的 minmod 运算。
10. Breiman L (2001). [Random Forests](https://doi.org/10.1023/A:1010933404324). 随机森林对照。
