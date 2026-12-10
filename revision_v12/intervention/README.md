# 配对波窗干预复现

本目录以二维横移圆形低速体的24种半径–深度组合为有限评价网格。每个几何保留两次独立观测；每次均以5%和9%完整介质做双向替换。固定20261115批序，EQTransformer共有600次从同一父检查点起算的60步训练。每个条件在48条相同宿主B记录上保存原始浮点P输出。完整供体在两份B输入上分别推理。逐几何两方向和两个观测实现中的自换，在验证原始记录逐元素相同后共享宿主结果；每个几何的5%宿主第0重复另外独立重跑一次，共24次。

在项目根 phase_structure_v4 中依次执行本目录的 paired_data.py、train.py --check-cpu、preflight.py、train.py、readout.py 和 verify.py。解释器为 revision_20261208/.runtime/python.exe，每次加 -X utf8。数据准备、预处理核对和读出均可用CPU；train.py 正式运行使用CUDA graph。运行 readout.py 前需已有校准组72个EQTransformer训练收据/结果及校准波形特征。一次中断后重新执行 train.py，会核对已完成文件及配置的SHA256并继续。设计和后续明确的推断范围见 protocol.md 及 protocol_addendum.md。

| 文件 | 内容 |
|---|---|
| selection.csv | 全部A组候选路径、同标签资格、实际入选。 |
| data/X**_*.npz | 两种介质的6 000点逐分量接收记录、P索引、窗中心、供体指向、局部差值及重算的XA。 |
| fits/几何_重复/宿主_条件.npz | 全可训练张量的参数增量（用names与sz还原块）、冻结投影P、训练损失、XA、同一宿主B上的48×6000个float32分数。完整宿主额存另一介质B上的完整输出。 |
| fits/几何_重复/*.json | 源数据、程序、方案及结果文件校验值，父检查点、训练配置与用时。 |
| readouts.csv | 768组条件读数；六种指定读出、联合模型的两个分块贡献与逐例恒等式误差。 |
| case_effects.csv、geometry_effects.csv、effects.csv | 有符号成对差逐例结果、每个几何的平均值和网格重抽摘要。primary 对应 S_minus_adj 与 w_only 的一行。 |
| wave_audit.csv、wave_summary.csv | 选道原始域与实际进网张量的扰动能量、P邻域变化、接缝和频带汇总。固定统计列沿用宿主均值与标准差。 |
| b_paths.csv、b_summary.csv | 同一B输入上的整曲线平均绝对差、全窗峰时、参考P前后100 ms内最大分数及变化。自然对照仅替换训练模型，B输入保持宿主。 |
| verification.json | 重新投影全量更新、独立SVD解、逐道曲线复算、独立自换训练、主要估计量的一致性记录。 |

s是几何S参考的41点窗，adj是提前60点的等长窗，wrong取相同几何的另一A源路径所对应的改变量并在窗内匹配三分量L2。采样率100 Hz。model和fixed_host_norm空间经过分量重排，检验在同一空间内逐分量完成。band_* 是窗内残差周期图三分量之和，经名义频带边界插值积分，nfft=512仅用于离散积分。所测效应合并真实介质对在该窗产生的所有振幅、相位及频谱变化。B上观察到的差异属于A训练观测扰动对固定B记录的迁移。


## 紧凑复核

compact_features.npz 包含72条居中介质读出训练向量、768条条件测试向量、张量范数位置及各配对索引。运行 `python verify_compact.py` 即可仅以NumPy独立拟合标准化、薄SVD、八主成分与岭回归，核对六条读出、两项分块及54条配对重抽区间。数值对照取 readouts.csv 与 effects.csv。需重建该小包时，在生成上述两表后运行 export_compact.py。完整权重更新和每道B的6 000点分数保存在 fits 子目录，可用 verify.py 校验。独立重取资料的大包与紧凑包可解压至同一 study 目录。
