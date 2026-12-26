# 骨架频率对分子近邻校正的影响及分块检索研究

五个最相似的分子可能共享一个骨架。A 直接选前五，B 每种骨架只选最相似的一个，直至凑满五种。当二者用于校正同一回归模型时，谁更准？当检索库变大时，两份名单怎样共享同一次扫描？

**预测结果随评价对象而变。** 在骨架分组下，ESOL 从分子等权改为骨架等权后，B 与 A 的排名反转。AqSolDB 使用全部 5,477 个合格结构重训后，B 的平均优势缩小且仍为正。另做 20 份等量抽样，5 份出现反转。单例骨架在两套数据中的表现方向不同。

**反转的具体位置随分折改变。** 将两个库各自的三种指纹半径和三种近邻数交叉，18 个配置中，从分子等权改为骨架等权后，A 的平均绝对误差减去 B 的平均绝对误差所得的差值均下降，11 个出现排名反转。在 ESOL 新增 500 次分折重训后，平均误差曲线的交点从原五轮的 0.751 移至 0.540。只在 ESOL 训练再直接预测 AqSolDB 时，两种计分都更偏向 A。

**检索中可以复用两路候选。** 固定全局编号与同分规则，局部 A 中有几种骨架，两份名单就共享几个编号。编码时只保留并集即可恢复两路有序结果。分区内骨架数量不足时允许短名单，在全局归并后检查。以下数值来自可复算的参考运行，不同机器的耗时与内存会变化。

| 模块 | 实验范围 | 关键结果与材料 |
|---|---|---|
| [频率与权重](EXTERNAL.md) | ESOL 801、AqSolDB 5,477，另 20 × 2,000 条子样本 | 101 个权重指数、四个频率层、整组重抽样及独立重训 |
| [稳健性与迁移](STABILITY.md) | 500 次重分折、200 种同分顺序、18 个参数配置 | 配对重抽、共享骨架、随机森林和直接跨库预测 |
| [匹配替补](MATCHING.md) | ESOL 固定替换数与相似度 | 同时报告未改变、匹配成功及失败的记录 |
| [精确检索与编码](SCALE.md) | QM9 四档库规模，最大 100,000 条 | 15 种检索配置和 8 种并集编码配置均还原全排序答案 |
| [同条件读盘对照](FAIR.md) | 1、2、4 进程，块排序与流式，四种请求 | 72 批计时，交付双路时共扫比两次扫描的中位数低 38.0% 至 51.5% |
| [进程管道回传](TRANSPORT.md) | 128 查询、四进程、五种请求、两次各 50 批 | 共扫节时 47.3% 和 50.2%。紧凑并集较共扫双名单少发 67.9% 字节，未稳定节时 |
| [百万结构检索](MILLION.md) | GuacaMol，32 个库外查询、1,000,000 个库结构 | 约 248 MiB 的预计算文件，Windows 两档上限与两种块长交叉，四组均通过逐项核验及额外的独立全排序 |

![两库连续评价权重和二十组子样本](reference/frequency.png)

左图横轴由骨架等权变化到分子等权，纵轴为 A 的 MAE 减 B 的 MAE。右图每对点代表同一抽样，编号 1–20 分别对应抽样种子 1729–1748。

![分折、权重与参数网格](reference/stability.png)

![实际进程响应的大小与计时](reference/transport.png)

## 快速复算

若已安装 [uv](https://docs.astral.sh/uv/)，可用以下命令直接运行。首次运行需要联网安装依赖并获取数据。

~~~bash
uv run --python 3.12 --with-requirements requirements.txt reproduce.py
~~~


参考环境为 64 位 Python 3.12.15、NumPy 2.5.5、pandas 3.1.2、scikit-learn 1.10.0、RDKit 2026.09.3、Matplotlib 3.11.2 和 Pillow 13.0.0。直接依赖见 `requirements.txt`，其中 RDKit 使用包管理器的版本写法。参考环境中 SciPy 为 1.18.1，匹配对照直接使用该依赖。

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

默认复算 ESOL、AqSolDB 和 QM9。百万库需要额外下载与预处理，复算方法见 [MILLION.md](MILLION.md)。仅做 ESOL 时，在命令最后加 `--esol-only`，执行到 `match_control.py` 为止。也可以在同一 Python 环境内逐行运行。

```bash
python run.py
python control.py
python stress.py
python stream_topk.py demo
python validate.py
python figures.py
python robustness.py
python match_control.py
python external_check.py
python frequency_checks.py
python scale_bench.py
python test_partition.py
python test_compact.py
python test_verifier.py
python test_transport.py
python parallel_scan.py
python fair_bench.py
python block_bytes.py
python union_payload.py
python report_figures.py
python transport_bench.py
python extension_figures.py
```

入口最后会比较关键数值，绝对容差为 `1e-7`，并检查各图能否读取。实测时间和峰值内存随机器变化，程序核对检索结果及候选数。成功时打印 `PASS`，子程序或校验失败时退出码非零。请保留 Python 默认的断言检查。重新运行会覆盖 `results/` 中的同名文件。`reference/` 保存汇总表和图供对照，不参与运算。

## 数据和使用范围

AqSolDB 和 QM9 的下载地址、文件校验值、筛选规则和局限分别见 [EXTERNAL.md](EXTERNAL.md) 和 [SCALE.md](SCALE.md)。ESOL 实验首次运行会从 [DeepChem 数据存储](https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv) 下载 `delaney-processed.csv`。离线运行可提前将同一文件原样放到 `data/delaney-processed.csv`。程序核对原始字节的 SHA-256，即使仅改变换行符也会拒绝读取。若校验失败，请核对来源、文件版本和下载是否完整。

```text
8c06a76f0c6487d29ab0f903e6a7a7139f189ab3c1178f159c8be8964602f189
```

- 仅读取 `smiles` 和实测列 `measured log solubility in mols per litre`。目标为摩尔浓度的常用对数 logS，数据表自带的 ESOL 预测列不作输入。
- 对 1,128 行 SMILES 做保留立体信息的规范化，按规范字符串合并为 1,117 个结构。11 组重复，其中 6 组的实测值有差异，逐组取 logS 算术平均。保留原始测量范围便于核查。
- 用 RDKit 计算不带手性的 Murcko 骨架。为避免把所有空骨架合并成一个大组，排除 316 个空骨架结构。分析纳入 801 个有环分子、268 种骨架，其中 197 种只有一个分子。最大组为苯环骨架 `c1ccccc1`，共 253 个分子。ESOL 结论限于此子集。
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

### 两个高贡献组与其余骨架

在骨架分组下，先在每条记录上计算绝对误差之差，再对每种骨架求和。五轮的 4,005 条记录涉及 801 个分子。112 个改善组共 +99.573，110 个退步组共 −72.736，46 个组持平，净值 +26.837。单苯环组和联苯组各占全部正贡献的 25.5% 和 27.4%。用抵消后的净值作分母会得到 94.6% 和 101.6%，这两个比值不能当成正贡献的份额。

| 固定预测下的测试组 | 分子数 | 分子平均差值 Δ | 带符号的合计 |
|---|---:|---:|---:|
| 单苯环 | 253 | +0.0201 | +25.384 |
| 联苯 | 39 | +0.1398 | +27.257 |
| 其余 266 组合计 | 509 | −0.0101 | −25.805 |

在查看原结果后，分别去掉单苯环、联苯和这两个组，重新划分并独立拟合。Δ 依次为 −0.0018、−0.0052、−0.0012。删除会同时改变训练数据和测试结构，不能用于推断因果关系。以上差值和总和在舍入前计算。

### 结论能否推广

- 五轮重复使用相同分子，最大骨架组每轮独占一折，所用训练集固定。固定预测，按完整骨架有放回重抽 20,000 次，种子 76。ESOL 骨架分组下按分子和按骨架计算 Δ 的中间 95% 范围分别为 [−0.0150, +0.0223] 和 [−0.0173, +0.0030]。区间只反映测试骨架构成的敏感性，未纳入重训波动。
- [AqSolDB 全量](EXTERNAL.md)的骨架分组 Δ 为分子等权 +0.01305、骨架等权 +0.00286。20 份子样本中 19 份带符号的 Δ 减小，5 份反转，样本之间可能重叠。出现反转的样本包括抽样种子为 1729 的一份。两套实验均在各自数据内重训，未做前瞻性盲测。
- [频率分层](reference/frequency_strata.csv)显示，ESOL 的 197 个单例骨架平均 Δ 为 −0.01015，AqSolDB 的 1,108 个单例则为 +0.00262。组频率用于解释测试误差，选邻时不使用测试标签或全局频率。
- 当 k 为 3、5、9 时，半径 2 的骨架划分 Δ 依次为 +0.0045、+0.0067、+0.0077。固定 k 为 5，将指纹半径改为 1 或 3，Δ 为 −0.0123 和 +0.0093。分组后仍有 12 个不同分子找到指纹相同的跨骨架邻居。
- 置换训练骨架标签 50 次，随机与骨架分组下的 MAE 为 0.6197、0.7211。进一步[匹配替换数量和相似度](MATCHING.md)，骨架分组下需要替换的 2,916 条记录中成功 2,558 条。成功记录上对照与 B 的 MAE 为 0.7143 和 0.7006。匹配失败记录上 B 比 A 差。
- 双邻域组合的骨架分组 MAE 为 0.7188，高于两种单独校正。每种权重的结果都应连同划分和参数报告。

![两套数据按骨架分组时的差值和重抽样范围](reference/group_ranges.png)

点为原样本差值，线段为固定预测下的重抽样分位数。molecule 表示分子等权，scaffold 表示骨架等权。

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
| | `neighbors.png`、`effects.png` | 前者展示种子为 2026 的一轮骨架划分中 ID 518 的邻居骨架及两种预测值，后者展示不同 k 的逐轮 Δ、均值和范围。 |

`validate.py` 从原 CSV 独立重建分析集，检查 50 折的样本覆盖、对应折大小和骨架隔离。它重算全体线性预测和校正公式，并对每折 ID 最小的三个测试分子重新选择邻居，逐个去掉训练邻居再做最小二乘拟合，共抽查 150 条记录。随机森林列用于复算误差，不在逐邻居重拟合检查内。

`robustness.py` 的 `scaffold_net.csv` 记录各组的带符号合计、正贡献份额和净值比。`strata.csv` 和 `strata_by_seed.csv` 汇总单苯环、联苯和其余骨架。`refits.csv` 与 `refits_by_seed.csv` 比较移除组别与指纹半径，`bootstrap.csv` 给出重抽样分位数。`report_figures.py` 读取本次结果，绘制 `group_ranges.png`、`scaling.png`、`frequency.png`、`packets.png` 与 `fair.png`。

## 分块归并验证

ESOL 两种划分五轮共 5,024,596 次逻辑比较，涉及 320,370 个不同的无序分子对。另用 [QM9 规模实验](SCALE.md) 测量 1 千、1 万、5 万、10 万条结构上的检索时间和进程峰值，比较 4 个块长的序列化字节和 1、2、4 个工作进程的读盘检索，均与完整排序核对。

`stream_topk.py` 使用标准输入输出，支持 `emit`、`mapper`、`reducer` 和本机 `demo`。在安装了依赖的 POSIX 环境中，可用下列管道演示按键排序和归并。

```bash
python stream_topk.py emit | python stream_topk.py mapper | LC_ALL=C sort | python stream_topk.py reducer
```

每个输入行包括一个至多 128 个分子的训练块及对应折的测试分子，分子记录仅含 ID、SMILES、骨架和折号。Mapper 以查询 ID 为键，只传出两份各至多五名的候选，每名记录相似度、ID 和骨架。Reducer 分别归并两份名单。对于 B，某个骨架代表若未进入本块前五，则该块已有五种不同骨架排名更高。全局合并后这五种骨架各自的最佳代表仍领先该候选，所以被舍弃者无法进入全局前五。统一的同分排序保证结论也适用于相似度并列的情况。

对种子为 2026 的一轮骨架划分，本机演示处理 29 个训练块、502,498 对相似度，Mapper 产生 4,553 行，两路各发送 22,765 个候选。归并得到 801 行，两份名单及次序全部匹配。此处统计逻辑候选条数，未计入输入复制、序列化字节或网络开销。程序仍计算全部相似度，未进行 Hadoop 集群测速。

![四档块长和两种库布局下的名单重叠与并集编码节省比例](reference/packets.png)

![同一文件上两次扫描与双路共扫的耗时](reference/fair.png)

[分区测试](test_partition.py)独立构造空分区、同分、局部和全局骨架不足等边界。工程结果限于单机。共扫减少重复工作，并集编码减少中间条目，两个效果分别计量。项目不据此推断网络节流或多节点加速。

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

11. Sorkun MC 等 (2019). [AqSolDB](https://doi.org/10.1038/s41597-019-0151-1). 外部数据及其来源。
12. Ramakrishnan R 等 (2014). [Quantum chemistry structures and properties of 134 kilo molecules](https://doi.org/10.1038/sdata.2014.22). QM9 结构库。
13. Fooladi H 等 (2025). [Evaluating machine learning models for molecular property prediction](https://doi.org/10.1021/acs.jcim.5c00475). 划分与分布外评估。
14. Ulrich N 等 (2025). [Prediction of the water solubility by a graph convolutional-based neural network on a highly curated dataset](https://doi.org/10.1186/s13321-025-01000-9). 水溶解度数据整理。
15. Dalke A (2019). [The chemfp project](https://doi.org/10.1186/s13321-019-0398-8). 指纹相似性检索。

16. [Khanna 与 Ranganathan (2011)](https://doi.org/10.1186/1758-2946-3-30). 单例和常见骨架的频数分布。
17. [Guo (2026 年在线发表)](https://pubmed.ncbi.nlm.nih.gov/42679554/). 分子活性预测中的分子等权和骨架等权覆盖率。这里考察绝对误差差值。
18. [Anand 等 (2025)](https://proceedings.mlr.press/v267/anand25a.html). 多样性约束的近似图检索。这里考察精确全扫描。
19. [Zhang 等 (2012)](https://doi.org/10.1145/2247596.2247602). 局部近邻与全局归并。
20. [Brown 等 (2019)](https://doi.org/10.1021/acs.jcim.8b00839). GuacaMol 数据来源。
21. [Harbecke 等 (2022)](https://aclanthology.org/2022.nlppower-1.4/). 在分类评价中改变类别频率的指数权重。
22. [Elastic 分组选优](https://artifacts.elastic.co/javadoc/org/elasticsearch/elasticsearch/6.1.4/org/apache/lucene/search/grouping/CollapsingTopDocsCollector.html). 按分组键选取代表。
23. [Elastic 分片合并](https://artifacts.elastic.co/javadoc/org/elasticsearch/elasticsearch/6.1.4/org/apache/lucene/search/grouping/CollapseTopFieldDocs.html). 归并各分片的分组结果。
24. [Williams (1949)](https://doi.org/10.1071/CH9490149). 平衡轮次内的先后顺序。
