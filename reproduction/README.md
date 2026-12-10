# Numerical reproduction package / 数值复算材料

## 运行

将此文件夹完整解压，使用装有 NumPy 的 Python 运行下列命令。程序按脚本所在位置定位数据，可在任意工作目录启动。以下示例假定当前工作目录为解压目录。

```sh
python reproduce.py --check --output reproduced.json
```

`--check` 将每个数值与随附 `reference_results.json` 比较，浮点绝对容差为 10⁻⁷。程序还逐介质对照居中库六折的存档预测并检查折划分。不指定 `--output` 时结果仅打印到终端。复核环境使用 Python 3 和 NumPy 2.5.4，无需 GPU。最终符号判定使用未取整的预测值。

**范围。** 该包从144个模拟介质的已提取表示重新拟合回归，复现校准主比较、共同冻结参照、三档排序、居中整组几何留出结果和表S10a。就训练窗干预，程序从每个条件的原始存档预测重算预定对照、表S10b的端点、96例的两种符号及文中数例。完整弹性正演波形、训练好的拾取器、重训日志及区域实测地震记录在该包的输入层级之前。包内收录原始内部比较方案及后续校准、干预记录。实测资料来源列于论文S8。

## Running the analysis

Unpack the entire folder and run the command above using Python with NumPy installed. The program resolves its inputs relative to its own file. With `--check`, it checks every result against `reference_results.json` at an absolute tolerance of 10⁻⁷. It also refits and checks all six grouped folds against the individual archived predictions. The reference run used NumPy 2.5.4. CPU execution is sufficient.

This package starts with the extracted representations of the 144 synthetic media. It refits readouts for both architectures, checks the order of predictions over the three reductions, and reproduces the gains for the common frozen baseline (Table S10a). For the training-window experiments it starts with the saved prediction for each intervention condition, combines those predictions by geometry and reproduces the bootstrap results (Table S10b) and all 96 paired sign comparisons. Regenerating the wavefields, fine-tuning the original pickers and rerunning the separate recorded-seismogram experiments require the upstream study materials.

## Data dictionary / 数据字典

| File or field | Description |
| --- | --- |
| `data/readout_inputs.npz` | Arrays are in the same order as `medium_id`. IDs beginning with C are centered media, IDs beginning with X are shifted media. Each three-digit suffix indexes radius (0.4, 0.6, 0.9, 1.2, 1.8, 2.6 km), depth (3, 5, 7, 9 km) and common reduction (2, 5, 9%). The first two indices determine the direction of shift. |
| `waveform_summary` | 144 × 2,417, A-set waveform stack and attributes under the calibrated velocity time base and band-edge integration. |
| `frozen_phasenet` | 144 × 256, A-set waveform representation from the frozen PhaseNet encoder. |
| `eqtransformer_updates`, `phasenet_updates` | 144 × 3 × 295 and 144 × 3 × 95 respectively. The second axis indexes minibatch orders 20261115, 20261116 and 20261117. The last axis holds the prespecified parameter-update features. |
| `data/centered_oof.csv` | 72 centered media per architecture, six fold assignments, numerical truth, archived solo predictions and three joint predictions. Used to verify the refit. |
| `data/training_windows.csv` | 768 rows: 24 geometries × 2 observation realizations × 2 donor directions × 8 conditions. Archive columns preserve geometry, radius, depth, shifted center coordinate, true host/donor reductions, sign, condition and frozen weight-only readout. `w_only` is a prediction on the numerical percent scale. The paired contrasts are in percentage points. |
| `arm` | `s` candidate window, `adj` adjacent window, `wrong` norm-matched perturbation from another path, `self` host self-swap, `host` intact host, `natural` entire donor training set, `fixed_s` and `fixed_adj` candidate and adjacent windows with host normalization held fixed. |

The calibrated waveform summaries come from `calibration/features.npz` (field `X_A_velocity_edges`). Frozen features and updates come from `analysis/phasenet_velocity.npz` and `analysis/eqtransformer_velocity.npz` (fields `F_A` and `P`). The CSV files preserve fields from `analysis/results/centered_oof.csv` and `intervention/readouts.csv` in the calibration/intervention archive. Numerical blocks retain their original precision. `SHA256SUMS.txt` identifies the released inputs, code and reference results.

The four historical files in `protocols/` preserve the internal comparison, calibration and intervention decisions in their original languages. Their scope and dates are part of the analysis record. The new common-baseline comparison, higher bootstrap count and sign diagnostic are identified as revision analyses in S10.

## Reading the output

A positive readout gain is the decrease in absolute error from adding the weights. Each fit learns column scaling, eight principal components and the ridge regression on the fitting media only. A strictly correct ordering requires the mean predictions across minibatch orders to rise at both the 2→5% and 5→9% steps in a geometry. The six centered folds test a separate held-geometry setting.

For training windows, the signed contrast is `(candidate−adjacent) × sign(donor−host)` and the distance gain is `abs(adjacent−donor)−abs(candidate−donor)`. Statistics are averaged across the two directions and two realizations within each geometry. Bootstrap sampling is stratified by shift side and keeps the four measurements together. The 4,000-draw and 200,000-draw intervals use the same seed and quantile method. They condition on the existing fitted readouts and grid. The seed check counts numerical changes in the lower endpoint.

