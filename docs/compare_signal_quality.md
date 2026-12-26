# EEG 信号质量对照

在 EEG-Agent-Core 下用 PowerShell 运行。脚本只读取已有批处理输出，不触发预处理或训练。需要 numpy、scipy、pandas。

## 当前 26 通道样本

```powershell
..\miniforge3\envs\eeg_agent\python.exe compare_signal_quality.py --layout 26 --new-26 D:\ZZZ\Dataset\preprocess_v2_smoke\smoke_jfogsx6c
```

## 正式全量

```powershell
..\miniforge3\envs\eeg_agent\python.exe compare_signal_quality.py
```

默认根目录为 D:\ZZZ\Dataset。26 通道旧版取 preprocess_26_20261210，新版取 preprocess_26_v2。native 旧版取 preprocess_native_20261211，新版取 preprocess_native_v2。两种布局独立比较。可用 --root 和 --output 更换根目录与输出位置，可用 --old-26、--new-26、--old-native、--new-native 直接指定各自目录。只比较单种布局时用 --layout 26 或 --layout native。缺少目录时明确报错，不自动使用小样本替代正式数据。

递归扫描 *_preprocessed.npz，优先使用同名 .metadata.json。支持 0.5、1、2 秒及其他已有窗长。旧版分散在多个目录时可以指向共同上级。重复出现同一布局、窗长、数据集和记录时停止，请指定单次运行目录，避免混用实验。只支持 Core 批处理格式，要求微伏、相同采样率（高于 120 Hz）、相同通道集合、窗口起止时间与状态。原始 BDF、MAT、历史独立脚本归档不直接参与。

## 阅读顺序

每次在 preprocessing_comparison 下创建独立结果目录。先看 comparison.json、errors.csv 和 coverage.csv。old_vs_new 的左侧为旧处理，右侧为新处理。new_3.1_vs_3.2 和 old_3.1_vs_3.2 在同一处理批次内以 TDBRAIN 为左侧、TDBRAIN_V3_2 为右侧，只有存在 3.2 文件时才展开。核对两批使用相同参数、采集起点和记录身份后再解释波形差异。脚本不自动校正时间偏移或极性。

- inventory.csv 与 inventory_summary.csv 覆盖所有成功索引的文件，含 QC、坏导、插值、ICA 和窗口保留情况。below_half 按保留率小于 50% 计数。未输出 NPZ 的记录若两侧都缺失，脚本无法发现。
- recordings.csv 按记录、布局和窗长对照。missing_left / missing_right 表示一侧缺少文件，no_common_windows 表示两侧均有文件但无共同窗口。按文件名中的完整记录标识配对，并核对 subject。通道按名称重排，窗口按开始样本、结束样本和状态精确取交集。window_jaccard 为交集数除以并集数。state_mismatch 单列时间一致但状态不同的窗口数。核查 diagnosis_changed 后再按诊断分组。
- states.csv 分开统计每条记录的各个状态。channels.csv 可按 channel 筛选 Cz、FCz 等。包含修复和合成电极，结合 inventory.csv 的 repaired、protected 和 virtual 解读。
- summary.csv 按比较方式、布局、窗长和数据集汇总。先取同一受试者多条记录的中位数，再跨人计算中位数和四分位数。每项 delta 为右侧减左侧，逐记录计算后汇总，不等于两组总体中位数之差。

## 指标限制

对共同保留窗逐通道去均值。rms_uv、ptp_uv、rmse_uv 单位为微伏。flat_fraction 和 over200_fraction 分别为 RMS 小于 0.05 微伏、绝对峰值大于 200 微伏的通道窗口占比。除比例和 FC 边统计外，记录级信号指标取通道窗口中位数。waveform_r 为对应波形的 Pearson 相关，常数通道相关留空。

采用整窗 Hann 周期图，频带按左闭右开 [1,4)、[4,8)、[8,13)、[13,30)、[30,45) Hz 积分，相对功率除以 [1,45) Hz 总功率。line_uv2 为工频 ±1 Hz 内功率，PRED_CT 和 HBN 用 60 Hz，其余用 50 Hz。0.5、1、2 秒频率栅格间隔分别为 2、1、0.5 Hz。短窗低频估计有限，45 Hz 低通后的工频残留仅供参考。

逐窗重算 Pearson FC，常数通道边按 Core 约定置零。fc_edge_mae 为所有唯一非对角边的平均绝对变化，fc_node_mae 为每个节点相连边平均绝对变化的窗口中位数。fc_relative_l2 为共同窗所有唯一边差值的 L2 范数除以左侧范数，分母为零时留空。

相关性高表示相似，FC 差异大表示变化大。两者都不能单独证明信号质量改善。结合保留率、剔除差异、伪影与频谱检查。不同布局、窗口长度与发布版本可包含同一批受试者，不可合并当作独立样本。
