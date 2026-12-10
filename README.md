# 震相拾取器微调权重对二维低速体波速降幅估计的增益

*When do phase-picker weight updates improve estimates of velocity reduction in a two-dimensional low-velocity inclusion?*

本库提供上述研究的实验代码与复现材料。模型在每个模拟介质的 48 道 A 组带标注记录上微调。降幅回归在 72 个居中介质上拟合，在半径和深度网格相同的 72 个横移介质上检验。CEED 与 INSTANCE 实测资料用于补充材料 S8 的拾取损失比较。实测记录未用于验证波速降幅。

## 快速复算

下列命令使用原研究的 Python 3.13.5，在仓库顶层运行。主文的回归和训练窗统计只需 NumPy。S8 实测复算对照表采用原环境的数值容差，请同时使用列出的 NumPy 和 pandas 版本。随后可从两版论文共用的绘图数据重绘六幅图。

```sh
python -m pip install numpy==2.5.4 pandas==3.1.0 matplotlib==3.11.2
python reproduction/reproduce.py --check --output reproduced.json
python revision_v12/intervention/verify_compact.py
python revision_20261208/field/transfer/verify.py
python revision_20261208/scale/scale_replay.py --from-traces --output results/radius
python figures/draw_zh.py
python figures/draw_en.py
```

| 论文位置 | 起点和产物 |
|---|---|
| 主文 §3、补材 S9–S10 | `reproduction/` 收录原精度的 144 个介质表示、居中库逐介质六折预测及 768 条换窗条件读数。程序重新拟合降幅回归、检验几何内三档排序、复算几何分层重抽区间，并同存档结果逐项比较。可复核的指标见 [数据字典](reproduction/README.md)。 |
| 主文 §3.4、补材 S5 | `revision_v12/intervention/verify_compact.py` 从冻结特征和条件向量分别重拟合六种读出，与存档逐项对照。程序还核对 54 项成对效应。预先设定的条件见 [换窗方案](reproduction/protocols/training_windows.md)。 |
| 补材 S6、S7 | `revision_20261208/scale/` 包含七个半径的逐道读数、筛选代码。S7 的每个供体、配对、种子和汇总表在 `revision_20261208/intervention/`，计算见同目录上一级的 `intervention.py`。 |
| 补材 S8 | `revision_20261208/field/transfer/` 包含匿名记录得分、分组、模型成员和校验和。离线程序核对分割，再按道、事件或序列等权重算实测结果。见[字段与筛选说明](revision_20261208/field/transfer/README_zh.txt)。 |
| 主文图 1–6 | `figures/art/data/` 包含两语共用的绘图数据。输出各在 `figures/zh/figures/`、`figures/en/figures/`，每图含 SVG、PDF 和 600 dpi PNG。绘图前请安装 Microsoft YaHei、Noto Sans CJK SC 或 Source Han Sans SC 中的一种。即使只绘英文稿，底图的排版也会查找中文字体。 |

## 数据从哪里来

- **合成介质和波形。** 本研究生成的二维弹性 P–SV 模型采用 100 m 网格、2 Hz 震源和四侧吸收层。几何、84 个居中或均匀介质的 SI 参数数组和散列在 `assets/synthetic/`。72 个横移介质由配对的居中介质平移 2 km 生成。A、B 两组交错取源，各含 4 源 × 12 台。正演程序根据这些模型计算粒子速度，再生成参考到时、带噪观测和训练窗。[Deepwave 弹性传播器](https://ausargeo.com/deepwave/reference_elastic)
- **CEED。** 加州地震资料来自 AI4EPS 发布的 CEED，原实验固定版为 `14ff42cd316731f41c685858e1d96434ac49ac0f`。历史分片目前返回 HTTP 404，原始哈希仍列于输入清单。可从 `3676395a1aea2ba454c44af00e11704cdc557564` 固定版恢复研究使用的观测，见下文。用于 S8 的是 NCEDC 2023 年的 `0000.parquet`、`0007.parquet` 及 2024 年的 `0006.parquet`。2023 年样本用于划分训练和验证，2024 年样本供测试；“北”和“南”是北加州样本内的两个地理子区。数据卡标注 MIT，并指定地震档案来源。匹配清单保留相对路径和 Parquet 行号，逐模型成员顺序在 `data/indices/ceed_training_membership.csv`。[CEED 可取的固定版本](https://huggingface.co/datasets/AI4EPS/CEED/tree/3676395a1aea2ba454c44af00e11704cdc557564) · [Zhu 等数据论文](https://doi.org/10.48550/arXiv.2502.11500) · [NCEDC](https://doi.org/10.7932/NCEDC)
- **INSTANCE。** 使用意大利 INGV 的 `Instance_sample_dataset_v3.tar.bz2`，从 10k 地震记录样例中按地震事件、速度通道、三分量完整性、人工 P 标注与元数据条件筛得 6,396 道。取得的是 `Instance_events_gm_10k.hdf5` 的地面运动记录。`data/indices/all_records.csv` 此处只列本研究 S8 的 6,396 条外测记录、HDF5 键及筛选后分组。数据提供者为 Michelini、Cianetti、Gaviano、Giunchi、Jozinović 和 Lauciani，许可为 CC BY 4.0。派生分数经过筛选、裁窗、预处理与模型评价。[INGV 数据发布及下载说明](https://www.pi.ingv.it/banche-dati/instance/) · [数据 DOI](https://doi.org/10.13127/instance) · [数据说明论文](https://doi.org/10.5194/essd-13-5509-2021)
- **预训练拾取器。** 使用 SeisBench 的 `original` PhaseNet v2 与 EQTransformer v3；四个权重及元数据文件的完整 SHA-256 在 [输入清单](sources/files.json)。程序从 SeisBench 官方文件服务取得固定版本，再按哈希验收。两个模型的原始元数据均标注 MIT。各第三方数据、软件和权重沿用提供方的署名与许可条件。[SeisBench](https://github.com/seisbench/seisbench) · [PhaseNet](https://doi.org/10.1093/gji/ggy423) · [EQTransformer](https://doi.org/10.1038/s41467-020-17591-w)

## 从输入波形重新训练

原计算环境为 Python 3.13.5、PyTorch 2.9.1+cu128、SeisBench 0.12.6、Deepwave 0.1.0、NumPy 2.5.4、SciPy 1.18.1。完整安装记录见 [requirements.lock.txt](requirements.lock.txt)。请按硬件安装相应 PyTorch 发行包。下面的 CUDA 示例使用原试验的 60 步拟合和三种批次顺序；复算表格只需上一节的 CPU 环境。

```sh
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
python -m pip install psutil threadpoolctl
python scripts/fetch_inputs.py parents
python revision_20261208/rebuild_clean.py --out ../wavegrid --all --threads 4 --check-adapt
python scripts/rerun_main_grid.py fit --arch phasenet --wave-root ../wavegrid --out results/grid
python scripts/rerun_main_grid.py fit --arch eqtransformer --wave-root ../wavegrid --out results/grid
python scripts/rerun_main_grid.py summarize --out results/grid
python scripts/rerun_windows.py --wave-root ../wavegrid --out results/windows --grid-fits results/grid
```

正演命令在尚不存在的目录生成新的波形和几何标签。先做单介质检查可将 `--all` 换成 `--ids C000`，均匀噪声参照 N00 会自动生成。主网格拟合也接受 `--ids C000`。局部换窗试跑可用 `--geom X00`，需先生成同一几何下 5% 和 9% 两个介质 X001、X002 的波形。默认换窗遍历全部 24 种几何，保存 600 次实际拟合、48 套配对观测和 768 个条件读数。省略 `--grid-fits` 时使用已归档的居中库权重投影来标定换窗读出。硬件、数值库及重新生成的波场会影响与存档结果的逐位一致性。一次完整干预的条件拟合文件约 1.48 GB，此外还需为配对输入、主网格波形和结果预留空间。

实测重训练还需下载数据并解包 INSTANCE。下载脚本逐文件核验 [SHA-256 清单](sources/files.json)，也可用 `--check-only` 离线验证。INSTANCE 压缩包约 1.78 GB。以下示例从仓库顶层运行，tar 的目标目录需先创建。

```sh
python scripts/fetch_inputs.py parents ceed-current instance
python scripts/restore_ceed.py
python -c "from pathlib import Path; Path('assets/source_documents/instance_sample/extracted').mkdir(parents=True,exist_ok=True)"
tar -xjf assets/source_documents/instance_sample/Instance_sample_dataset_v3.tar.bz2 -C assets/source_documents/instance_sample/extracted
python scripts/rerun_field.py --out results/field --ceed-index assets/source_documents/ceed_recovered/ceed_nc_geographic_matched.csv
```

当前发布的 Parquet 用不同的行号存储部分相同记录。恢复程序按事件与台站复合键定位 1,968 条冻结记录，检验三分量、单位及 P、S 样点和标注类型，并逐条比较完整 3 × 12,288 个 float32 样点的 SHA-256。对 13 条预先登记的记录，需先执行登记的分量极性变换才能与原研究全波形逐位吻合。恢复包只分发哈希和变换标志，所用波形全部由读者从提供方下载。本机输出的索引保留原记录顺序、分割、标签和成员关系。13 条记录恢复的是旧分析所用的 Z 分量方向。当前产品物理极性的判定应以发布者说明为准。直接套用新版行号或跳过极性处理会影响复现。经核对，677 条记录需要重新定位，复原后的 5,648 个训练张量及 474 个测试张量、裁窗起点和 P 标注与原分析逐一相同。若已有原分片，可用 `python scripts/fetch_inputs.py ceed --check-only` 核验，随后省略 `--ceed-index` 使用原索引。

CEED 作者与 NCEDC 提供本研究的加州记录。NCEDC 希望使用者同时注明数据中心及参与台网。冻结的实测索引包含 BK、NC、BG、PB、BP、CI、GM、NN、PG、SB 与 GS 台网，台站标识见 `station_id`。本文的分组与极性恢复规则是对 CEED 分发版所做的研究加工，下载的波形沿用提供方及相应台网的使用条款。[NCEDC 署名要求](https://www.ncedc.org/acknowledge.html) · [档案及公开使用说明](https://registry.opendata.aws/northern-california-earthquakes/)

该入口按冻结的 16 份成员清单和逐道独立裁窗规则重新微调 PhaseNet，在同一批 474 条 CEED 和 6,396 条 INSTANCE 测试记录上输出逐模型损失与峰时误差。原始事件的标识来自公开数据。论文表 S8 的数值和按序列重抽的区间可由上述匿名逐道包离线复核。

## 复现范围

本次发布在独立复制的目录中验证了正文回归和换窗复算、补材 S8 的五张结果表及中英文各六幅图的再生成。另从输入介质实际运行了均匀参照 N00 的 CPU 正演，并用训练端读取了新生成的波形和标签。从原 C000 居中模型的存档波形出发，以原 GPU 环境分别重新微调 PhaseNet 与 EQTransformer，各跑三种批次顺序。所得波形摘要、两种模型的权重投影及冻结 PhaseNet 特征与随稿回归输入逐元素一致。另从存档波形重跑 X00 的 5%/9% 双向换窗，32 条条件预测与存档逐项相同。在实测部分，北、南各复训一份检查点，474 条 CEED 和 6,396 条 INSTANCE 的逐道损失与峰时误差均与存档吻合。整套 144 个介质和 16 个实测模型均有运行入口，发布时间没有重新执行所有训练。

`revision_20261208/` 与 `revision_v12/` 保留原计算代码和方案，便于核对预处理、张量更新、干预对照与后续校准。历史审计程序包含对早期检查点及旧诊断波形的散列比对，运行它们的完整归档另有数据依赖。上列入口分别说明本仓库能直接复算或重新生成的部分。库中包含模型输入约定和公开下载地址，模型权重、第三方原始地震波形、未公开稿件及大体积训练中间件均由各自来源管理。

**English quick start.** Use Python 3.13.5 and the package versions in the first command block for the archived numerical checks. Run `python reproduction/reproduce.py --check` to refit the regressions from the archived representations and recompute the signed window contrasts. Run `python revision_20261208/field/transfer/verify.py` for the independent field-record analysis. The source inventory pins the CEED revision and shards, the INGV INSTANCE v3 sample, and the two SeisBench parent checkpoints. The upstream commands regenerate wavefields, train the pickers, and evaluate the recovered readouts. Field recordings assess picking losses under different sampling weights. The velocity-reduction target is evaluated in simulated media.

