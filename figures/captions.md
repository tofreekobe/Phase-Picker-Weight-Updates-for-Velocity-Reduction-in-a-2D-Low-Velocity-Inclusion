# 图注 / Figure captions

## 图1　固定源检几何下的降幅估计与训练波窗干预

（a）居中模型C321和横移模型X321的半径均为1.2 km，圆心深7 km。点线标出C321中S03–R09的最短走时路径。（b）每个介质的A、B组各含48道。X为波形摘要，W为从同一架构的预训练检查点微调得到的权重更新表示。用居中库拟合回归系数，再用同一组系数预测横移库的降幅。（c）X321和X322在观测重复0的S03–R09路径有相同的离散P标签。上图为两档降幅的含噪Z速度，下图为9%供体换入5%宿主时分别施加的两个窗内增量。两窗均取中心样点前后各20点，邻窗比候选窗提前0.60 s。两个方向的替换均在A组完成，替换后重新微调。B组始终使用宿主记录。

**Fig. 1  Acquisition geometry, velocity-reduction readouts and paired interventions on training waveforms**

(a) The centered C321 and shifted X321 inclusions have a radius of 1.2 km and a center depth of 7 km. The dotted curve is the minimum-time geometric path for S03–R09 in C321. The center of a shifted inclusion lies at a horizontal coordinate of 10 or 14 km, depending on the geometry. (b) Sets A and B each have four sources and share 12 receivers, giving 48 traces per set and medium. For each medium, the P references on the 48 A-set records provide the labels for fine-tuning. W summarizes the norms of the updates and projections of their directions. X combines stacked P-aligned waveforms with median trace attributes. Subscripts indicate the source set. Scaling, eight-component PCA and ridge regression are fitted on 72 centered media and held fixed for the 72 shifted media. (c) Noisy vertical velocities for S03–R09 in shifted geometry X32, observation 0. The two reductions share a sampled P reference on this path. The lower traces show the tapered changes applied to the 5% host using the 9% donor in separate candidate- and adjacent-window arms. Each window extends 20 samples to either side of its center at 100 Hz. The candidate center is the sample nearest the midpoint of the two geometric S references, and the adjacent center is 0.60 s earlier. The EQTransformer picker was fine-tuned again for each intervention. For each of the 24 geometries, the signed prediction contrast includes both swap directions and two observation realizations. Set B retains the host records. Other controls are reported in Figure 6 and Supplement S5.

## 图2　两档降幅之间P参考样点不同的路径数及速度时钟校准

（a，b）居中和横移模型各含24种半径—深度组合。每格对应一种几何的96个源检对，格内数字为5%和9%降幅在粒子速度记录的物理时钟上对应不同P参考样点的源检对数。两图共用色阶。计数为零表示该几何的96个源检对在两档降幅下的参考样点均相同。（c）两库合计13 824条介质—源检记录的经验累计分布。横轴为原索引和校准索引各自对应的样点物理时刻与连续P参考时刻之差，单位为ms。（d）相对均匀介质的5%振幅阈值初动时差与连续几何P时差的绝对偏差，实心圆为中位数，空心菱形为95%分位数。几何延迟不超过10⁻⁷ ms者归入零延迟组。居中库零与非零组各有5 448、1 464道，横移库为5 499、1 413道。

**Fig. 2  Paths with different sampled P references at 5% and 9% reduction, and timing calibration**

(a, b) Counts of source–receiver pairs with different sampled P references at 5% and 9% reduction, out of 96 pairs per radius–depth combination. Both grids use the same count scale. A zero means the indices coincide on all 96 paths. (c) Empirical distributions of the physical time of the sample selected under each indexing convention minus the continuous P reference, pooled over 13,824 medium–path records. (d) Median and 95th percentile of the absolute difference between the shift in the onset defined by a 5% amplitude threshold and the geometric P delay, both relative to the homogeneous medium. Median and 95th-percentile values are marked by filled circles and open diamonds, respectively. Geometric delays of at most 10⁻⁷ ms are assigned to the zero-delay group. Zero- and nonzero-delay group sizes are 5,448 and 1,464 for centered media, and 5,499 and 1,413 for shifted media.

## 图3　相同P参考下的双分量速度及两种降幅的波形差

居中模型C321（5%）和C322（9%）的圆半径为1.2 km，圆心深7 km，源检对为S03–R09。（a，b）模拟起点后前1 000个无噪速度样点（100 Hz，取自施加训练渐消之前的记录）的北向和向上分量。（c）同一路径9%与5%记录的波形差，按前者减后者计算。（d）括线标出的时段按原始样点放大，纵轴与（c）相同。符号标出各分量绝对差最大处，标注值保留该处速度差的正负号，单位为mm/s。所有横轴均相对共同P参考3.244494 s。阴影表示P属性窗[−0.20，+0.50) s。点线和虚线分别表示纯P和纯S几何传播走时加上震源矩峰时0.75 s所得的参考时刻，两者相隔1.826223 s。Z分量的差峰+12.53 mm/s出现在S参考前43.22 ms，单道波形仍不能判定后续波包的相别。

**Fig. 3  Two-component velocity traces and differences at a common P reference**

Centered models C321 (5%) and C322 (9%) have a radius of 1.2 km and a center depth of 7 km. (a, b) Northward and upward particle velocities on path S03–R09 for the first 1,000 samples after the simulation origin (100 Hz, noise-free and before the training taper). (c) The 9% trace minus the 5% trace for each component. (d) Samples in the interval bracketed in (c), plotted on the same vertical scale. For each component, the symbol marks the signed difference where its absolute value is largest (mm/s). Time is relative to the common P reference at 3.244494 s. Shading marks the P attribute window [−0.20, +0.50) s. The dotted and dashed lines mark pure-P and pure-S geometric traveltimes plus the 0.75 s source-moment peak time. They are 1.826223 s apart. The peak difference in vertical velocity (+12.53 mm/s) precedes the S reference by 43.22 ms. The phase composition of the later packet remains unresolved.

## 图4　校准方案和波形参照对权重更新增益的影响

点表示基准方案的MAE减去联合或替代方案的MAE，正值表示误差降低，单位为百分点。横线为两种圆心横移方向内按几何重抽4 000次的95%分位区间，竖虚线示内部参照0.30。两面板横轴范围不同。（a）训练标签与波形对齐采用同一种时钟，谱积分取自同一Welch谱，首行为校准主比较。（b）前六行分别在A组观测参照中加入权重更新后重取八维。“各自的冻结特征”取自待比较架构本身，“共同冻结”比较统一采用未经微调的PhaseNet特征；其中加入EQTransformer更新为事后比较。末行固定B组摘要，将A组摘要换成其权重更新。

**Fig. 4  Gains from weight updates under alternative calibrations and waveform baselines**

(a) For each time base, the same Welch spectrum is integrated in two ways. The original method integrates between in-band bins. The calibrated method interpolates spectral density at the band edges before integration. The time base sets the nearest sample for supervision and waveform alignment. The first row is the primary comparison. (b) All rows use the physical time base and edge interpolation. The first six rows compare an A-set representation alone and with updates from the same traces, retaining eight components in both cases. The family-specific frozen row uses waveform features from the corresponding pretrained picker. The common frozen row uses PhaseNet waveform features for both pickers (post hoc common-baseline comparison, Table S10a). The final row holds the B-set summary fixed and compares adding A-set weights with adding the A-set summary. Points show the decrease in MAE from baseline to candidate, in percentage points. Bars are 95% percentile intervals from 4,000 resamples of 24 geometries stratified by shift direction, conditional on the fitted readouts and batch orders. Solid and dashed lines mark zero and the internal scale of 0.30 points. The panels have different horizontal scales. The ordered-waveform intervals are 0.00016–0.00106 and 0.00048–0.00087 points for EQTransformer and PhaseNet.

## 图5　各横移几何的误差变化及三档降幅的预测分布

（a，b）在每种几何内，对三个降幅和三个批序的绝对误差取平均，再用波形基准的MAE减去联合回归的MAE，单位为百分点。数值带符号，两图共用以零为中心的色标。EQTransformer和PhaseNet分别有16/24和18/24种几何的MAE下降。（c）每个点为一个几何在该降幅下三种批序的平均预测，各档各有24个点。横坐标保留预测值，纵向错开重合点。短实线为档内平均预测，虚线为该档真值。三档预测全部排对的几何数，波形基准为21/24，加EQTransformer为18/24，加PhaseNet为21/24。

**Fig. 5  Geometry-specific changes in error and predictions at three velocity reductions**

(a, b) Cells show the A-set waveform-summary MAE minus the MAE after adding weight updates from the same traces, in percentage points. Values are averaged across the three reductions and three batch orders for each radius and center depth. Both panels use the same symmetric, zero-centered scale. MAE decreases in 16 of 24 geometries for EQTransformer and 18 of 24 for PhaseNet. (c) Each readout has 24 points per reduction, one per geometry after averaging predictions across the three batch orders. The waveform baseline is identical across model families and is plotted once. At each reduction level, the rows show the waveform summary alone, with EQTransformer updates and with PhaseNet updates, from top to bottom. The horizontal coordinate is the predicted reduction. Vertical offsets separate coincident predictions. The short black tick below each row marks its mean across geometries. Dashed lines indicate the corresponding target (2%, 5% or 9%). Correct ordering of all three levels occurs in 21, 18 and 21 of the 24 geometries for the three readouts, respectively.

## 图6　替换训练波窗后仅权重预测的定向差异

（a）各项比较按供、宿主设定降幅的高低给预测差赋号。前两行共用候选窗减邻窗的同一点估计，分别显示原定4 000次及事后20万次按横移方向分层的95%几何重抽样区间，其余横线为4 000次重抽所得区间。候选窗按几何S参考定位。邻窗提前0.60 s，异道扰动在同一候选时段匹配原始范数。整套供体记录的对照另列。（b）原始三分量扰动范数比的经验分布覆盖24种几何×2个方向×2套观测×8条配对路径。（c）每点为同一几何、同一替换方向两次观测的平均D。细线连结两个方向，右列标出横移侧及双向均值，单位为降幅百分点。

**Fig. 6  Signed changes in weight-only predictions after training-window replacement**

(a) A positive candidate-minus-adjacent contrast means that the candidate prediction is higher for a 9% donor or lower for a 5% donor. Rows 1 and 2 show the same mean contrast with 95% percentile intervals from the planned 4,000 draws and post hoc 200,000 draws. Both calculations hold the fitted readout fixed and resample the same 24 geometries within each shift direction. Other intervals use 4,000 draws. The candidate center is the midpoint of the two geometric S references, rounded to the nearest sample. The adjacent window is 0.60 s earlier. The other-path perturbation has the same raw norm as the candidate perturbation. The whole-donor contrast is printed below the axis. (b) Cumulative distribution of raw three-component perturbation norms for 768 paired selected paths (24 geometries × 2 directions × 2 realizations × 8 traces), expressed as the ratios identified in the legend. (c) Lines connect the two swap directions within each geometry after averaging its two realizations. The last column gives the shift side and mean over directions, in percentage points.