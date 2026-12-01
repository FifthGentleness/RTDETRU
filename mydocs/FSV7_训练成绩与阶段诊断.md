# FSV7 训练成绩与阶段诊断

**B** 是双创新基线 DSAWACGAv5-P2SPDOKMFSV7，**S** 是同基座的 BlockSparse V1。对照均以 B/S 为主，原生 Baseline2 只列在相关参照。结构和论文依据见 [FSV7 结构设计与论文依据](FSV7_结构设计与论文依据.md)。

- **总表**提供 CSV、峰值与末轮、同预算/历史峰值及末窗的 B/S 差值。每行的「走势」跳到该运行的曲线与停续训记录。
- **同预算峰值差**为变体的 AP 峰值减对应基线在该变体实际记录轮次内的峰值，末窗取最后最多 10 个共同轮次逐轮相减后求均值。**历史峰值差**使用 B/S 各自完整 350 轮峰值。单位均为百分点。Edge 只取分叉 e310–350 的 41 条记录。
- **停续训说明**引用当时复盘。记录只说明形成建议的依据；日志缺少实际中断原因时明确标出。阶段诊断单独注明固定权重、同类覆盖和离线回放的口径。

## 结论与实验优先级

- **结构标杆为 AIFI-BlockSparse V1。** 350 轮日志峰值 AP 32.189%，基础版 31.943%，差 +0.246 pp。同协议 best 权重复评 AP75 33.548% 对 33.051%，差 +0.497 pp。S 的末 20 轮 AP 均值领先 0.133 pp，e350 单点低 0.022 pp。AIFI 下一步先拆 V1 的路由与位置编码，再验证受限 P3 读出。P5RoutedP3 到 e295 的峰值 32.142%，有继续做对照的价值。
- **损失方向先拆 DSAW-v4 的增益。** v4 峰值 32.046%，较 B +0.103 pp，来自单次运行。关闭分类增权与 L1 调制后的 IoUOnly 峰值 31.449%。这个消融同时改变两项权重，宜做 2×2 单因素对照。Edge 追加段 CSV 峰值 32.020%@e310，独立可归属权重只有 e350 last，复评 31.8536%。
- **LateMarginalCoverage 建议结束当前三项全开的配置。** 新损失生效前已领先 B，权重接近满额时末 10 轮仅领先 B 0.059 pp、落后 S 0.355 pp。若复验，先从同一后期权重分叉，只开启末层边缘项。 [失败复盘](#latemarginalcoverage-失败复盘)
- **解码器先验证 D3 框搭配 D2 分类。** B 的 D2→D3 原生 AP 32.183%→31.943%。固定 D3 框、取 D2 的完整类别输出，离线 AP 32.262%，相对 B 原生 +0.319 pp。这个增益来自同权重回放。S 的原生 D3 比 D2 高 0.145 pp，出口需按模型分别判断。
- **高 IoU 候选不足、Top-300 漏选和末层分类是三处可量化缺口。** B 小目标几何 R75 从全候选 53.197% 到 Top-300 48.386%，D3 为 50.757%。短边 <8 px 小目标在 D3 的几何 R75 / 同类 R75 仅 31.465% / 27.674%。全体 GT 中 16,938 个没有 IoU≥0.75 的候选，另有 2,254 个有几何候选但缺同类候选。三处缺口分别用覆盖、类别与排序指标验收。

## 1. 数据范围与对照协议

**B** 为 `rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7`，**S** 为同基座 `-AIFI-BlockSparse`。当前快照含 **120 个匹配家族前缀的训练目录（B + 119 个变体）**，均有 `results.csv`。另登记名称非标准且启动权重未知的 SQAv2-FT8，以及原生、单改、早期融合和原生 BlockSparse 对照。当前模型目录有 **275 份家族 YAML**，归一化已知拼写别名后，155 份暂无对应训练目录。

66 个 AIFI 变体属于第 3 节的 FSV7 家族运行子集。各运行的停训、续训与风险记录见 [逐变体走势](#5-逐变体走势与历史判断)。

- 训练日志的 AP 为项目验证 `mAP50-95(B)`。总体指标以百分比显示，差值用百分点（pp）。P/R 是项目原生验证指标。峰值行按 AP 选取，同分取最早一轮。独立 AP50 峰值另列。末窗取最多 10 个共同轮次，末 20 AP 为本运行最多最后 20 条独立记录的均值。
- 按训练最后全局轮号计，<100、100–349、≥350 的运行分别为 **69 / 45 / 6**。Edge 从 e310 分叉，按其 41 条追加记录计算独立预算时，三档为 **70 / 45 / 5**。
- CSV 每轮有 13 个数值字段，覆盖 P、R、AP50、AP、train/val 的 GIoU/cls/L1 与三个参数组 LR。日志 AP75、逐类、分尺寸、query 中间量和真实部署性能需要配套诊断产物。目录只留 CSV 的变体无法从该文件还原这些中间量。
- B 的训练配置记录为 VisDrone、640、350 轮、batch 4、AdamW、`lr0=1e-4`、`weight_decay=1e-4`、seed 0、AMP 关。S 有同类超参记录，保存的 model 字段指向 last，`nbs` 落盘不同。多数变体无独立 args，表中对齐轮次是历史对照，跨种子波动及启动条件还需配对复验。 [B 训练配置](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7/args.yaml) · [S 训练配置](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse/args.yaml)
- 固定权重主协议为 VisDrone val **548 图、38,759 GT**，640×640 拉伸、FP32、RGB/255，保留全部 300 输出，无 NMS 或置信度截断。几何 Rthr 指任意候选达到 IoU 门槛的 GT 比例，同类 Rthr 另要求候选 argmax 类别正确。两者允许候选在不同 GT 间复用。正式 AP 使用逐类一对一匹配及分数排序。小目标按 640 输入 `sqrt(w×h)<32 px`，中和大目标边界为 96 px。分组 AP 另受匹配和忽略规则影响，表内标明来源。 [固定权重主协议](reference/RTDETR_VisDrone_四组权重分阶段诊断.md)

## 2. 续训切片与检查点勘误

- **DSAW-v4** 外部 CSV 到 e315，从检查点提取的存档历史到 e343，两者重叠段逐字段一致，峰值均为 32.046%@e309，e343 AP 为 31.802%。主表以当前 CSV 为准。
- **DSAW-v4-Edge** 384 行的前 343 行逐字段等于原 v4 存档，追加 e310–e350 共 41 行。用追加段计算峰值 32.020%@e310，e350 31.854%。现存 Edge `best.pt` 内嵌 `dsaw_v4`，EMA 871/871 张量与原 v4 best 相等。e310 属于训练日志观测，已有独立 Edge `last.pt` 的 e350 复评。 [v4 检查点历史](../runs/diagnostics/fsv7_dsaw_iouonly_20261118/full_v4_checkpoint_history.json) · [Edge 检查点核对](../runs/diagnostics/fsv7_dsaw_v4_best/edge_checkpoints_report.md)
- **HNSA** 已有 133 轮日志和顶层 last。峰值 30.219%@e131，e133 30.195%，最近 10 轮对 B/S 为 −0.032/−0.663 pp。**Decoder-P2Proposal32** 当前能找到同名 YAML，训练日志峰值 29.156%@e103，105 轮末窗对 B/S 差值见总表。 [HNSA 日志](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-HNSA/results.csv) · [P2Proposal32 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-P2Proposal32.yaml)

## 3. 全量训练指标

变体使用基线后缀显示，每一行链接到原始 CSV。每个方向按自身观察到的 AP 峰值排列，训练预算在末轮列。YAML 列的 query 数与层数是**当前配置声明**，后缀说明特殊 decoder；P2Proposal32 训练期在常规 300 之外并入 32 个 P2 proposal，推理末端仍取 300。其他自定义头的附加槽位、DN 和得分策略以对应源码为准。权重列同时检查运行顶层与 weights 子目录。— 表示该表缺对应记录。

### 基线（1 组）

| 运行 · CSV | 末轮 | 峰轮 | 峰轮 AP / AP50 / P / R | 末轮 AP / AP50 / P / R | 独立 AP50 峰值 | 末20 AP 均值 | 同预算峰值 ΔB / ΔS | 历史峰值 ΔB / ΔS | 同轮末窗 ΔB / ΔS | YAML query×层 | 本地权重 / args |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [B · 基础版](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7/results.csv) · [走势](#运行-001) | e350 | e265 | 31.943 / 51.459 / 64.154 / 50.287 | 31.906 / 51.367 / 63.806 / 50.429 | 51.459@e265 | 31.779 | +0.000 / -0.246 | +0.000 / -0.246 | +0.000 / -0.080 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml) | [best.pt](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7/weights/best.pt) · [last.pt](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7/weights/last.pt) · [args](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7/args.yaml) |

### AIFI 与跨尺度交互（66 组）

本表合入 AIFI 专项复核的模块改动、源码和同预算峰值差。对照 B/S 的峰值只在各变体已记录的前 N 轮取最大值，末窗差对齐最后最多 10 个轮次。B/S、P3Subcell、P5RoutedP3/V2、mHCPFBSA、PDSF、HNSA 有部分可核对的 `args.yaml` 或检查点元数据，多数运行仅有聚合 CSV。名义数据划分与初始权重、续训经历、历史代码等条件的核验范围见 [AIFI 原始复核](FSV7_训练成绩与阶段诊断.md#1-数据范围与对照协议)。

| 运行 · CSV | 末轮 | 峰轮 | 峰轮 AP / AP50 / P / R | 末轮 AP / AP50 / P / R | 独立 AP50 峰值 | 末20 AP 均值 | 同预算峰值 ΔB / ΔS | 历史峰值 ΔB / ΔS | 同轮末窗 ΔB / ΔS | YAML query×层 | 本地权重 / args | 核心改动 · 源码 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [AIFI-BlockSparse](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse/results.csv) · [走势](#运行-002) | e350 | e298 | 32.189 / 51.683 / 63.901 / 50.755 | 31.884 / 51.331 / 64.212 / 50.035 | 51.815@e264 | 31.912 | +0.246 / +0.000 | +0.246 / +0.000 | +0.080 / +0.000 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse.yaml) | [best.pt](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse/weights/best.pt) · [last.pt](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse/weights/last.pt) · [args](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse/args.yaml) | YAML 与 B 只差第 10 层。P5 按栅格展开，每 4 个连续 token 为一块，以块均值点积给各头共用路由，保留 top-4 和自身块。每个 query 通常可读 16–20 个键；实现仍先算全矩阵再遮蔽。这里的位置编码还随输入进入 V 和残差流。 [源码](../ultralytics/nn/extra_modules/aifi_block_sparse.py) |
| [AIFI-P5RoutedP3](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P5RoutedP3/results.csv) · [走势](#运行-003) | e295 | e250 | 32.142 / 51.552 / 63.383 / 50.487 | 31.718 / 51.445 / 63.888 / 50.402 | 51.644@e272 | 31.809 | +0.199 / -0.020 | +0.199 / -0.047 | +0.046 / -0.184 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P5RoutedP3.yaml) | [best.pt](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P5RoutedP3/best.pt) | P5 对连续 4 token 的条带共享 top-4+自身路由。独立的 96 宽 4 头 P3 查询对本 P5 网格的 4×4 P3 子位置读全细节，对其他入选网格读摘要，以去均值有界残差回写 P3，供原融合层使用。 [源码](../ultralytics/nn/extra_modules/aifi_p5_routed_p3.py) |
| [AIFI-P3Subcell](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P3Subcell/results.csv) · [走势](#运行-004) | e350 | e259 | 31.979 / 51.702 / 65.056 / 49.848 | 31.399 / 50.926 / 63.860 / 49.826 | 51.702@e259 | 31.518 | +0.036 / -0.210 | +0.036 / -0.210 | -0.371 / -0.452 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P3Subcell.yaml) | [best.pt](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P3Subcell/weights/best.pt) · [last.pt](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P3Subcell/weights/last.pt) · [args](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P3Subcell/args.yaml) | 第 10 层同时读第 4 层 P3 与投影 P5：每个 P5 位置对其 2×2 P3 子胞构造有符号对比、水平/垂直差分及相位交互共 9 组描述子，query 条件的联合注意力后仍输出单一 P5 图（Weber 局部对比与 SARD 结构张量思路）。 [源码](../ultralytics/nn/extra_modules/aifi_p3_subcell.py) |
| [AIFI-LASER](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-LASER/results.csv) · [走势](#运行-005) | e273 | e232 | 31.736 / 51.275 / 62.837 / 50.260 | 31.493 / 50.792 / 63.747 / 49.743 | 51.275@e232 | 31.602 | -0.207 / -0.426 | -0.207 / -0.453 | -0.230 / -0.477 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-LASER.yaml) | — | 以基础版稠密 MHA 为起点，使用同一权重计算 log-sum-exp 值聚合，由逐通道零门注入相对普通聚合的修正。 [源码](../ultralytics/nn/extra_modules/aifi_laser.py) |
| [AIFI-AgentAttentionV2](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-AgentAttentionV2/results.csv) · [走势](#运行-006) | e320 | e303 | 31.654 / 51.234 / 63.789 / 49.887 | 31.427 / 51.173 / 64.448 / 49.967 | 51.234@e303 | 31.485 | -0.289 / -0.535 | -0.289 / -0.535 | -0.166 / -0.378 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-AgentAttentionV2.yaml) | — | 将 agent 数从 49 增至 144，位置编码只进 Q/K，从原 V 加 3×3 DWConv 局部补充。 [源码](../ultralytics/nn/extra_modules/aifi_agent_attention_v2.py) |
| [AIFI-PRepBN](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-PRepBN/results.csv) · [走势](#运行-007) | e266 | e261 | 31.628 / 51.117 / 63.299 / 50.099 | 31.539 / 51.142 / 63.549 / 49.819 | 51.220@e250 | 31.560 | -0.315 / -0.534 | -0.315 / -0.561 | -0.229 / -0.491 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-PRepBN.yaml) | — | 将 AIFI 两处 LN 换为 `LN(x) + gamma*(BN(x)-LN(x))`，`gamma` 从零起步，BN 在 B×N token 上统计。 [源码](../ultralytics/nn/extra_modules/aifi_prep_bn.py) |
| [AIFI-QKNorm](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-QKNorm/results.csv) · [走势](#运行-008) | e275 | e245 | 31.426 / 51.072 / 64.574 / 49.377 | 31.125 / 50.563 / 64.321 / 48.836 | 51.072@e245 | 31.145 | -0.517 / -0.736 | -0.517 / -0.763 | -0.648 / -0.913 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-QKNorm.yaml) | — | 对稠密注意力投影后的 Q/K 按头做 L2 归一化，再用学习缩放控制 logits；不更改可见 token 集合。 [源码](../ultralytics/nn/extra_modules/aifi_qknorm.py) |
| [AIFI-TGHBSA](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-TGHBSA/results.csv) · [走势](#运行-009) | e224 | e192 | 31.413 / 50.726 / 63.284 / 49.207 | 31.325 / 50.850 / 63.376 / 49.749 | 50.850@e224 | 31.280 | -0.048 / -0.444 | -0.530 / -0.776 | -0.030 / -0.435 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-TGHBSA.yaml) | — | 在原版块稀疏路径旁增设二维块超图，用带距离衰减的动态关联汇聚并回写，学习门融合两路。 [源码](../ultralytics/nn/extra_modules/aifi_tg_hbsa.py) |
| [AIFI-PDSF](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-PDSF/results.csv) · [走势](#运行-010) | e260 | e237 | 31.376 / 50.614 / 63.471 / 49.672 | 31.204 / 50.408 / 63.242 / 49.700 | 50.614@e237 | 31.140 | -0.413 / -0.786 | -0.567 / -0.813 | -0.534 / -0.760 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-PDSF.yaml) | [last.pt](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-PDSF/last.pt) | 第 10 层整体换成 RSRT-DETR 的 PDSF（DOI 10.1109/TGRS.2026.3677535）：全局极性注意力（qg 联合投影、5×5 DWConv、逐头幂参数）加 PDSF 自带 FFN，固定 20×20 输入。 [源码](../ultralytics/nn/extra_modules/pdsf_attention.py) |
| [AIFI-BlockSparseV2](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV2/results.csv) · [走势](#运行-011) | e193 | e191 | 31.362 / 50.627 / 63.459 / 48.852 | 31.324 / 50.529 / 63.124 / 49.604 | 50.629@e182 | 31.253 | +0.065 / -0.366 | -0.581 / -0.827 | +0.052 / -0.344 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV2.yaml) | — | 将 P5 的 1×4 条带分块换为 4×4 空间块；各头用投影后的 Q/K 独立选块，仍保证自身块可见。 [源码](../ultralytics/nn/extra_modules/aifi_block_sparse_v2.py) |
| [AIFI-Neighborhood](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-Neighborhood/results.csv) · [走势](#运行-012) | e244 | e241 | 31.343 / 50.559 / 63.437 / 49.314 | 31.165 / 50.348 / 63.146 / 49.263 | 50.559@e241 | 31.233 | -0.281 / -0.819 | -0.600 / -0.846 | -0.293 / -0.803 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-Neighborhood.yaml) | — | 保留基础版的完整全局 MHA，旁接由门控制的 7×7 滑窗邻域注意力。 [源码](../ultralytics/nn/extra_modules/aifi_neighborhood.py) |
| [AIFI-RABSA](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-RABSA/results.csv) · [走势](#运行-013) | e195 | e194 | 31.189 / 50.784 / 63.198 / 49.810 | 31.167 / 50.769 / 62.874 / 49.849 | 50.784@e194 | 31.004 | -0.134 / -0.539 | -0.754 / -1.000 | -0.164 / -0.527 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-RABSA.yaml) | — | 保留图像间稀疏掩码，先让 16 个内容自适应寄存器读取图像，再把其 K/V 接入主 softmax；另有零门控制的读出残差。 [源码](../ultralytics/nn/extra_modules/aifi_rabsa.py) |
| [AIFI-PDSF-BlockSparse](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-PDSF-BlockSparse/results.csv) · [走势](#运行-014) | e219 | e219 | 31.155 / 50.343 / 63.662 / 49.437 | 31.155 / 50.343 / 63.662 / 49.437 | 50.343@e219 | 30.932 | -0.306 / -0.702 | -0.788 / -1.034 | -0.338 / -0.714 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-PDSF-BlockSparse.yaml) | — | PDSF 的两个极性分支都改用原版 BlockSparse 路由（块 4、top-4+自身）：路由器用块均值点积加固定正弦位置编码，PDSF 的学习型 K 编码与 Q/K/V 投影保持不变。 [源码](../ultralytics/nn/extra_modules/pdsf_block_sparse.py) |
| [AIFI-MiTA](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-MiTA/results.csv) · [走势](#运行-015) | e221 | e187 | 31.112 / 50.469 / 64.706 / 48.312 | 31.046 / 50.177 / 63.958 / 48.519 | 50.477@e196 | 30.922 | -0.349 / -0.745 | -0.831 / -1.077 | -0.380 / -0.762 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-MiTA.yaml) | — | 用 25 个 landmark 形成共享压缩 K/V 和每个专家的 64 个候选；每个 query 选择一个专家。 [源码](../ultralytics/nn/extra_modules/aifi_mita.py) |
| [AIFI-DFA](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DFA/results.csv) · [走势](#运行-016) | e189 | e189 | 30.907 / 50.109 / 63.361 / 48.644 | 30.907 / 50.109 / 63.361 / 48.644 | 50.314@e179 | 30.739 | -0.358 / -0.766 | -1.036 / -1.282 | -0.264 / -0.773 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DFA.yaml) | — | 用低频和高频两路亲和注意力替代单一全局注意力，以学习门混合两路输出。 [源码](../ultralytics/nn/extra_modules/aifi_dfa.py) |
| [AIFI_ForegroundGuided](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_ForegroundGuided/results.csv) · [走势](#运行-017) | e136 | e133 | 30.324 / 49.191 / 62.191 / 47.088 | 30.230 / 49.176 / 62.082 / 47.489 | 49.216@e131 | 30.176 | -0.010 / -0.693 | -1.619 / -1.865 | +0.036 / -0.638 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_ForegroundGuided.yaml) | — | 用 GT 框投影到 P5 的前景标签训练 token 分类器，推理用其预测给稠密注意力 logits 加可门控的先验。 [源码](../ultralytics/nn/extra_modules/aifi_foreground_guided.py) |
| [AIFI-P5RoutedP3V2](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P5RoutedP3V2/results.csv) · [走势](#运行-018) | e133 | e132 | 30.311 / 49.049 / 62.378 / 47.100 | 30.300 / 49.081 / 62.312 / 47.405 | 49.081@e133 | 30.040 | +0.019 / -0.706 | -1.632 / -1.878 | +0.017 / -0.614 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P5RoutedP3V2.yaml) | [last.pt](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P5RoutedP3V2/last.pt) | 将 P5 FFN 从 V1 的 1,024 增至 2,048，P3 写回换成前景条件门，并引入有界的 P3→P5 显著性回传。 [源码](../ultralytics/nn/extra_modules/aifi_p5_routed_p3_v2.py) |
| [AIFI-BlockSparse-AIFI-TokenSwap](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse-AIFI-TokenSwap/results.csv) · [走势](#运行-019) | e153 | e149 | 30.230 / 49.276 / 61.505 / 47.473 | 30.077 / 49.077 / 62.081 / 47.150 | 49.276@e149 | 29.984 | -0.521 / -1.272 | -1.713 / -1.959 | -0.536 / -1.264 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-TokenSwap.yaml) | — | 从 S 出发，保留自身块和键数量。当前配置最多对 10% 的 P5 查询块，用 4 个块外 token 替换一个已选的非自身块；是否交换由跨头、块内平均的稠密注意力权重决定。 [源码](../ultralytics/nn/extra_modules/aifi_token_swap.py) |
| [AIFI-HNSA](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-HNSA/results.csv) · [走势](#运行-020) | e133 | e131 | 30.219 / 49.169 / 62.220 / 47.889 | 30.195 / 49.223 / 61.837 / 47.933 | 49.257@e126 | 30.067 | -0.073 / -0.798 | -1.724 / -1.970 | -0.032 / -0.663 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-HNSA.yaml) | [last.pt](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-HNSA/last.pt) | P5 将 2×2 块的显著路由和局部邻域合并，另读 P4 细节。在 FPN 以 Y5 上采样引导 P4 的 4×4 块交互。两处均有粗块压缩和 ConvGRN-FFN。 [源码](../ultralytics/nn/extra_modules/aifi_hnsa.py) |
| [AIFI-BA](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BA/results.csv) · [走势](#运行-021) | e137 | e137 | 30.173 / 49.328 / 62.286 / 47.928 | 30.173 / 49.328 / 62.286 / 47.928 | 49.338@e136 | 30.038 | -0.179 / -0.844 | -1.770 / -2.016 | -0.117 / -0.790 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BA.yaml) | — | 从 P5 估计能量和场景温度，训练时以 Gumbel 扰动选择低能量 K/V，验证时确定性选择；所有 Q 共享同一组候选。 [源码](../ultralytics/nn/extra_modules/aifi_boltzmann.py) |
| [AIFI-CoupledGraph](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-CoupledGraph/results.csv) · [走势](#运行-022) | e117 | e111 | 29.948 / 48.560 / 61.611 / 46.890 | 29.846 / 48.538 / 61.406 / 46.999 | 48.715@e115 | 29.659 | -0.048 / -0.596 | -1.995 / -2.241 | +0.098 / -0.534 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-CoupledGraph.yaml) | — | 第 10 层先跑原生 P5 AIFI，再把 P3 与编码后 P5 各卷到 64 通道图变量上做 4 步耦合图展开（外观加权 restriction/prolongation，LaplNet 启发），输出精修 P3 与编码 P5 两条流，精修 P3 接原 CCFFP2V7；两个输出选择器只做路由。 [源码](../ultralytics/nn/extra_modules/aifi_coupled_graph.py) |
| [AIFI_RetrievalAugmented](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI_RetrievalAugmented/results.csv) · [走势](#运行-023) | e115 | e110 | 29.787 / 48.531 / 60.842 / 47.075 | 29.674 / 48.299 / 61.316 / 46.636 | 48.531@e110 | 29.497 | -0.072 / -0.659 | -2.156 / -2.402 | -0.018 / -0.676 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_RetrievalAugmented.yaml) | — | 基础版稠密图内注意力之外，从跨图 FIFO 队列中按 token 相似度检索，并经零门注入；训练更新队列，验证复用。 [源码](../ultralytics/nn/extra_modules/aifi_retrieval_augmented.py) |
| [AIFI-SigAttn](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-SigAttn/results.csv) · [走势](#运行-024) | e113 | e111 | 29.615 / 48.210 / 61.191 / 46.482 | 29.535 / 48.080 / 61.401 / 46.168 | 48.210@e111 | 29.317 | -0.186 / -0.783 | -2.328 / -2.574 | -0.102 / -0.811 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-SigAttn.yaml) | — | 每头用可调温度 `tau` 缩放 logits，权重使用逐键 sigmoid，不做行归一化；所有键可见，当前实现的 V 也接收位置编码。 [源码](../ultralytics/nn/extra_modules/aifi_sig_attn.py) |
| [AIFI-BlockSparseQHGate](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseQHGate/results.csv) · [走势](#运行-025) | e112 | e112 | 29.582 / 48.216 / 60.857 / 47.247 | 29.582 / 48.216 / 60.857 / 47.247 | 48.224@e110 | 29.307 | -0.189 / -0.807 | -2.361 / -2.607 | -0.105 / -0.850 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseQHGate.yaml) | — | 保留原版稀疏路由和位置约定，在输出投影前对每个 query 的各头输出乘 `2*sigmoid` 门，初值为 1。 [源码](../ultralytics/nn/extra_modules/aifi_qhgate.py) |
| [AIFI-AgentAttention](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-AgentAttention/results.csv) · [走势](#运行-026) | e111 | e111 | 29.201 / 48.401 / 62.185 / 46.531 | 29.201 / 48.401 / 62.185 / 46.531 | 48.401@e111 | 28.732 | -0.509 / -1.188 | -2.742 / -2.988 | -0.501 / -1.281 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-AgentAttention.yaml) | — | P5 的 400 个 token 通过 49 个可学习 agent 做两阶段注意力；Q/K/V 都来自加了位置编码的特征，未加入 V2 的 DWConv 补充。 [源码](../ultralytics/nn/extra_modules/aifi_agent_attention.py) |
| [AIFI-BlockSparseV8](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV8/results.csv) · [走势](#运行-027) | e98 | e98 | 29.064 / 47.573 / 61.200 / 45.942 | 29.064 / 47.573 / 61.200 / 45.942 | 47.573@e98 | 28.601 | -0.051 / -0.834 | -2.879 / -3.125 | +0.055 / -0.632 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV8.yaml) | — | 推理沿用原版掩码；训练时把同层稠密注意力汇总成分块软目标，用 KL 约束稀疏路由。 [源码](../ultralytics/nn/extra_modules/aifi_block_sparse_v8.py) |
| [AIFI-SET](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-SET/results.csv) · [走势](#运行-028) | e113 | e113 | 29.029 / 48.096 / 61.002 / 46.139 | 29.029 / 48.096 / 61.002 / 46.139 | 48.096@e113 | 28.547 | -0.772 / -1.369 | -2.914 / -3.160 | -0.857 / -1.566 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-SET.yaml) | — | 以 rFFT、复数卷积与学习增益提取频谱修正来构造 Q/K；V 仍来自原特征。 [源码](../ultralytics/nn/extra_modules/aifi_spectral.py) |
| [AIFI-BlockSparse-Pola](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse-Pola/results.csv) · [走势](#运行-029) | e110 | e110 | 28.933 / 48.132 / 61.701 / 45.840 | 28.933 / 48.132 / 61.701 / 45.840 | 48.132@e110 | 28.469 | -0.755 / -1.456 | -3.010 / -3.256 | -0.743 / -1.544 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse-Pola.yaml) | — | 在原版 BlockSparse 的块支持集内加零初始化的逐头极性修正：保留带符号 logits，用 ∣Q∣·∣K∣ 总质量与带符号点积之差估计正负抵消量，除以 (总质量+1) 后经 tanh 有界增益加回；可见集合与单次 softmax 不变。 [源码](../ultralytics/nn/extra_modules/aifi_block_sparse_pola.py) |
| [AIFI-BlockSparse-SLGM](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse-SLGM/results.csv) · [走势](#运行-030) | e99 | e99 | 28.581 / 47.380 / 60.526 / 45.452 | 28.581 / 47.380 / 60.526 / 45.452 | 47.380@e99 | 28.000 | -0.623 / -1.317 | -3.362 / -3.608 | -0.582 / -1.278 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse-SLGM.yaml) | — | 保持 BlockSparse 的掩码和位置路径，在可见键内按加权 Q/K 邻域统计估计并归一化距离，以距离项修正 logits；配置最大强度 0.25、30 轮渐增。 [源码](../ultralytics/nn/extra_modules/aifi_slgm.py) |
| [AIFI-BlockSparseV5](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV5/results.csv) · [走势](#运行-031) | e80 | e79 | 27.944 / 45.798 / 59.785 / 44.003 | 27.886 / 45.646 / 59.386 / 43.724 | 45.798@e79 | 27.229 | -0.294 / -0.794 | -3.999 / -4.245 | -0.205 / -0.793 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV5.yaml) | — | 只在原版路由中对块均值向量做 L2 归一化并乘逐维缩放；仍使用共享掩码，token 注意力的 softmax 不改。 [源码](../ultralytics/nn/extra_modules/aifi_block_sparse_v5.py) |
| [AIFI_FoundationDistill](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_FoundationDistill/results.csv) · [走势](#运行-032) | e61 | e61 | 26.852 / 43.935 / 56.843 / 42.329 | 26.852 / 43.935 / 56.843 / 42.329 | 43.935@e61 | 25.929 | +0.113 / -0.386 | -5.091 / -5.337 | +0.177 / -0.327 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_FoundationDistill.yaml) | — | 以稠密 AIFI 为前向，训练时从离线 `.npy` 教师特征为 P5 token 加余弦对齐；需要可用的教师目录、样本名和匹配的空间坐标。 [源码](../ultralytics/nn/extra_modules/aifi_foundation_distill.py) |
| [AIFI-BlockSparseV3](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV3/results.csv) · [走势](#运行-033) | e61 | e61 | 26.669 / 43.929 / 57.276 / 42.376 | 26.669 / 43.929 / 57.276 / 42.376 | 43.929@e61 | 25.592 | -0.070 / -0.569 | -5.274 / -5.520 | -0.040 / -0.543 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV3.yaml) | — | 在空间分块上组合逐头 Q/K 路由与归一化、路由权重偏置、无位置编码的 V、DWConv 局部分支和零初始化输出门。 [源码](../ultralytics/nn/extra_modules/aifi_block_sparse_v3.py) |
| [AIFI-BlockSparseV14](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV14/results.csv) · [走势](#运行-034) | e58 | e58 | 26.314 / 43.085 / 56.726 / 41.854 | 26.314 / 43.085 / 56.726 / 41.854 | 43.085@e58 | 25.324 | -0.185 / -0.629 | -5.629 / -5.875 | -0.043 / -0.587 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV14.yaml) | — | 沿用 V12 的 CDF 自适应选择参数，但改回与原版相同的全矩阵打分加掩码路径。 [源码](../ultralytics/nn/extra_modules/aifi_block_sparse_v14.py) |
| [AIFI-DualAxisEntmax](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DualAxisEntmax/results.csv) · [走势](#运行-035) | e62 | e62 | 26.059 / 43.856 / 57.757 / 42.023 | 26.059 / 43.856 / 57.757 / 42.023 | 43.856@e62 | 24.956 | -0.808 / -1.278 | -5.884 / -6.130 | -0.804 / -1.300 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DualAxisEntmax.yaml) | — | 第 10 层换成行/列双轴竞争注意力：α=1.5 精确 entmax 产生精确零支持，配自适应 logit scale（CoMatch 双 softmax 与 ICLR 2026 稀疏注意力思路的适配）。 [源码](../ultralytics/nn/extra_modules/aifi_dual_axis_entmax.py) |
| [AIFI-DiffAttn](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DiffAttn/results.csv) · [走势](#运行-036) | e60 | e60 | 25.867 / 43.485 / 57.050 / 41.812 | 25.867 / 43.485 / 57.050 / 41.812 | 43.485@e60 | 24.750 | -0.771 / -1.248 | -6.076 / -6.322 | -0.845 / -1.362 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DiffAttn.yaml) | — | 把两路全精度 softmax 注意力按每头学习系数相减（初值 0.2），共用浮点 V，V 不含位置编码。 [源码](../ultralytics/nn/extra_modules/aifi_differential.py) |
| [AIFI_RetrievalBlockSparse](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI_RetrievalBlockSparse/results.csv) · [走势](#运行-037) | e56 | e56 | 25.698 / 43.202 / 57.063 / 41.774 | 25.698 / 43.202 / 57.063 / 41.774 | 43.202@e56 | 24.375 | -0.463 / -1.027 | -6.245 / -6.491 | -0.551 / -1.121 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_RetrievalBlockSparse.yaml) | — | 把图内路径换为原版块稀疏，另接位置无关的跨图 token 检索分支，由独立零门加入。 [源码](../ultralytics/nn/extra_modules/aifi_retrieval_block_sparse.py) |
| [AIFI-BlockSparseV6](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV6/results.csv) · [走势](#运行-038) | e55 | e55 | 25.281 / 41.883 / 55.404 / 40.857 | 25.281 / 41.883 / 55.404 / 40.857 | 41.883@e55 | 24.106 | -0.861 / -1.311 | -6.662 / -6.908 | -0.792 / -1.386 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV6.yaml) | — | 将每块的路由描述子由均值改为 `[均值, 标准差]`，保持共享 top-k 和 token 注意力不变。 [源码](../ultralytics/nn/extra_modules/aifi_block_sparse_v6.py) |
| [AIFI-DTSBS](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-DTSBS/results.csv) · [走势](#运行-039) | e54 | e54 | 25.236 / 42.560 / 57.442 / 41.028 | 25.236 / 42.560 / 57.442 / 41.028 | 42.560@e54 | 23.845 | -0.760 / -1.219 | -6.707 / -6.953 | -0.800 / -1.434 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DTSBS.yaml) | — | 掩码和 softmax 不变，在值侧对每个被选中的 token 乘一个内容参与度，零门使初值为 1。 [源码](../ultralytics/nn/extra_modules/aifi_dts_bs.py) |
| [AIFI-CPAFFN](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-CPAFFN/results.csv) · [走势](#运行-040) | e50 | e50 | 25.228 / 41.881 / 55.756 / 40.631 | 25.228 / 41.881 / 55.756 / 40.631 | 41.881@e50 | 23.942 | -0.216 / -0.849 | -6.715 / -6.961 | -0.068 / -0.818 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-CPAFFN.yaml) | — | 保留原版注意力，在 FFN 的 GELU 等原激活之外，增加逐通道分段线性修正及零门。 [源码](../ultralytics/nn/extra_modules/aifi_cpa_ffn.py) |
| [AIFI-MuViT](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-MuViT/results.csv) · [走势](#运行-041) | e46 | e46 | 24.861 / 41.246 / 55.979 / 39.448 | 24.861 / 41.246 / 55.979 / 39.448 | 41.246@e46 | 23.132 | +0.007 / -0.795 | -7.082 / -7.328 | -0.017 / -0.852 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-MuViT.yaml) | — | 对齐 P3/P4/P5 的归一化坐标并加入尺度嵌入，让 P5 查询同时读取三个尺度的 K/V，输出仍为 P5。 [源码](../ultralytics/nn/extra_modules/aifi_muvit.py) |
| [AIFI-BlockSparseV16](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV16/results.csv) · [走势](#运行-042) | e42 | e42 | 24.593 / 41.118 / 54.951 / 39.901 | 24.593 / 41.118 / 54.951 / 39.901 | 41.118@e42 | 22.643 | +0.399 / -0.391 | -7.350 / -7.596 | +0.281 / -0.488 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV16.yaml) | — | 在原版 P5 块稀疏全局支路旁并联 7×7 窗口的级联组注意力，局部分支输出乘逐通道 `gamma`。 [源码](../ultralytics/nn/extra_modules/aifi_block_sparse_v16.py) |
| [AIFI-ASConvFFN](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-ASConvFFN/results.csv) · [走势](#运行-043) | e47 | e47 | 24.432 / 41.223 / 56.141 / 39.351 | 24.432 / 41.223 / 56.141 / 39.351 | 41.223@e47 | 22.837 | -0.647 / -1.327 | -7.511 / -7.757 | -0.435 / -1.273 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-ASConvFFN.yaml) | — | 稀疏注意力保持原样，在 FFN 的隐藏通道并联 3×1 和 1×3 深度卷积，各由零初始化门控制。 [源码](../ultralytics/nn/extra_modules/aifi_as_conv_ffn.py) |
| [AIFI-BinaryAttention](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BinaryAttention/results.csv) · [走势](#运行-044) | e52 | e52 | 24.189 / 40.409 / 54.112 / 39.393 | 24.189 / 40.409 / 54.112 / 39.393 | 40.409@e52 | 23.113 | -1.573 / -2.116 | -7.754 / -8.000 | -1.358 / -2.055 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BinaryAttention.yaml) | — | 只把每个头的 Q/K 二值化后打分，V 保留浮点；位置编码只用于 Q/K，仍做全局 softmax。 [源码](../ultralytics/nn/extra_modules/aifi_binary_attention.py) |
| [AIFI-ASB](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-ASB/results.csv) · [走势](#运行-045) | e37 | e37 | 23.958 / 40.014 / 54.709 / 38.383 | 23.958 / 40.014 / 54.709 / 38.383 | 40.014@e37 | 21.649 | +0.429 / -0.216 | -7.985 / -8.231 | +0.456 / -0.135 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-ASB.yaml) | — | 保留原版掩码，对二维块摘要锚进行双向选择性状态空间扫描，门控后将锚上下文回写原图。 [源码](../ultralytics/nn/extra_modules/aifi_asb.py) |
| [AIFI_RegisterBlockSparse](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI_RegisterBlockSparse/results.csv) · [走势](#运行-046) | e41 | e41 | 23.916 / 39.873 / 53.497 / 39.156 | 23.916 / 39.873 / 53.497 / 39.156 | 39.873@e41 | 22.152 | -0.015 / -0.931 | -8.027 / -8.273 | -0.086 / -0.830 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_RegisterBlockSparse.yaml) | — | 把可学习寄存器与图像 token 拼进同一次块稀疏注意力；图像行总能读寄存器列，寄存器输出训练时还接受图级类别 BCE。 [源码](../ultralytics/nn/extra_modules/aifi_register_block_sparse.py) |
| [AIFI-BlockSparseV9](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV9/results.csv) · [走势](#运行-047) | e44 | e44 | 23.810 / 40.661 / 55.267 / 39.224 | 23.810 / 40.661 / 55.267 / 39.224 | 40.661@e44 | 22.117 | -0.727 / -1.570 | -8.133 / -8.379 | -0.648 / -1.447 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV9.yaml) | — | 把 V6 的均值+标准差路由和 V7 的全图块均值压缩支路组合；当前 V9 实现未引入 V8 的 KL。 [源码](../ultralytics/nn/extra_modules/aifi_block_sparse_v9.py) |
| [AIFI-mHCPFBSA](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-mHCPFBSA/results.csv) · [走势](#运行-048) | e38 | e38 | 23.644 / 39.514 / 53.303 / 38.511 | 23.644 / 39.514 / 53.303 / 38.511 | 39.514@e38 | 21.341 | +0.115 / -0.706 | -8.299 / -8.545 | -0.085 / -0.715 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-mHCPFBSA.yaml) | [last.pt](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-mHCPFBSA/last.pt) | 四机制组合：4 流超连接（Birkhoff 多面体 Sinkhorn 混合）、三段渐进聚焦块稀疏注意力（stage1 块 top-6 → token top-16 → top-8）、混频 2D RoPE（只进 Q/K）、统计 top-k 空间 FFN（mu+κ·σ 门）。 [源码](../ultralytics/nn/extra_modules/aifi_mhc_pfbs.py) |
| [AIFI-DGMB](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-DGMB/results.csv) · [走势](#运行-049) | e36 | e36 | 23.579 / 39.138 / 52.831 / 37.881 | 23.579 / 39.138 / 52.831 / 37.881 | 39.138@e36 | 21.099 | +0.206 / -0.422 | -8.364 / -8.610 | +0.257 / -0.319 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DGMB.yaml) | — | 在原版 BlockSparse 前后加记忆桥：先从可学习记忆读出，再用按块顺序的 delta 更新构建状态并回写，读和输出各有独立零门。 [源码](../ultralytics/nn/extra_modules/aifi_dgmb.py) |
| [AIFI-DWSA](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DWSA/results.csv) · [走势](#运行-050) | e37 | e37 | 23.556 / 39.014 / 53.277 / 37.314 | 23.556 / 39.014 / 53.277 / 37.314 | 39.014@e37 | 21.124 | +0.027 / -0.618 | -8.387 / -8.633 | +0.002 / -0.589 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DWSA.yaml) | — | 第 10 层注意力换成 NLformer 去噪空间注意力（窗口 5、KV 重叠比 0.5 的空间二阶项加秩-2 修正），保留原 AIFI FFN；仅此一层变化。 [源码](../ultralytics/nn/extra_modules/aifi_dwsa.py) |
| [AIFI-BlockSparseV17](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV17/results.csv) · [走势](#运行-051) | e40 | e40 | 23.492 / 39.819 / 53.036 / 38.717 | 23.492 / 39.819 / 53.036 / 38.717 | 39.819@e40 | 21.267 | -0.286 / -1.242 | -8.451 / -8.697 | -0.664 / -1.377 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV17.yaml) | — | 去掉 V16 的外层零门，只保留局部投影末端零 BN；先局部窗口更新，再用更新后的 P5 特征执行全局块路由。 [源码](../ultralytics/nn/extra_modules/aifi_block_sparse_v17.py) |
| [AFFI-TWCBS](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AFFI-TWCBS/results.csv) · [走势](#运行-052) | e36 | e36 | 23.404 / 38.880 / 53.664 / 37.281 | 23.404 / 38.880 / 53.664 / 37.281 | 38.880@e36 | 21.017 | +0.031 / -0.597 | -8.539 / -8.785 | +0.044 / -0.532 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-TWCBS.yaml) | — | 按可能匹配的 TWCBS 配置：原版 BlockSparse 做第一次更新，再对更新后的特征跑共享权重的第二程，由零门控制校正量。 [源码](../ultralytics/nn/extra_modules/aifi_twc_bs.py) |
| [AIFI-LeaveOneOutRidge](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-LeaveOneOutRidge/results.csv) · [走势](#运行-053) | e32 | e32 | 22.474 / 37.372 / 52.007 / 36.169 | 22.474 / 37.372 / 52.007 / 36.169 | 37.372@e32 | 19.602 | -0.005 / -0.549 | -9.469 / -9.715 | +0.065 / -0.451 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-LeaveOneOutRidge.yaml) | — | 第 10 层用图像条件的岭回归闭式留一预测替代注意力混合：逐头可学习 ridge（初始 0.03，界 0.005–0.25），键值投影加读出线性层，保留原 FFN（ViT³ 与 Gated KalmaNet 思路）。 [源码](../ultralytics/nn/extra_modules/aifi_leave_one_out_ridge.py) |
| [AIFI-CoPPEBS](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-CoPPEBS/results.csv) · [走势](#运行-054) | e36 | e36 | 22.355 / 38.186 / 51.928 / 37.138 | 22.355 / 38.186 / 51.928 / 37.138 | 38.186@e36 | 20.091 | -1.018 / -1.646 | -9.588 / -9.834 | -1.003 / -1.579 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-CoPEBS.yaml) | — | 按可能匹配的 CoPEBS 配置：固定 2D 位置编码外，叠加内容门控沿栅格累积的语义位置，再送入原版 BlockSparse 路由。 [源码](../ultralytics/nn/extra_modules/aifi_cope_bs.py) |
| [AIFI-SAGFFN](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-SAGFFN/results.csv) · [走势](#运行-055) | e27 | e27 | 21.084 / 35.164 / 48.618 / 34.486 | 21.084 / 35.164 / 48.618 / 34.486 | 35.164@e27 | 17.940 | -0.053 / -0.545 | -10.859 / -11.105 | +0.100 / -0.341 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-SAGFFN.yaml) | — | 原 BlockSparse 注意力保持，FFN 隐层每 token 乘 `1+tanh(...)`，以显著性门调整更新幅度。 [源码](../ultralytics/nn/extra_modules/aifi_sag_ffn.py) |
| [AIFI-BlockSparseV15](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV15/results.csv) · [走势](#运行-056) | e23 | e23 | 20.161 / 33.894 / 46.670 / 34.105 | 20.161 / 33.894 / 46.670 / 34.105 | 33.894@e23 | 16.080 | +0.168 / -0.295 | -11.782 / -12.028 | +0.215 / -0.314 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV15.yaml) | — | 保留稠密掩码、每块 4 token 和共享路由，把 1×4 条带换成 2×2 空间块。 [源码](../ultralytics/nn/extra_modules/aifi_block_sparse_v15.py) |
| [AIFI-DirectionalRelation](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DirectionalRelation/results.csv) · [走势](#运行-057) | e27 | e27 | 19.931 / 34.386 / 47.822 / 34.193 | 19.931 / 34.386 / 47.822 / 34.193 | 34.386@e27 | 16.853 | -1.206 / -1.698 | -12.012 / -12.258 | -1.171 / -1.612 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DirectionalRelation.yaml) | — | 读取第 6 层 P4 与投影 P5：每方向的 4 通道 P4 对比特征经 Q/K 相似度生成有界关系分（每头上限 2.0、初始偏置 0.25），逐头加到稠密 P5 logits 上（StructSA + QUEST 思路）。 [源码](../ultralytics/nn/extra_modules/aifi_directional_relation.py) |
| [AIFI-BlockSparseV4](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV4/results.csv) · [走势](#运行-058) | e22 | e22 | 19.701 / 32.989 / 47.085 / 33.101 | 19.701 / 32.989 / 47.085 / 33.101 | 32.989@e22 | 15.464 | +0.086 / -0.294 | -12.242 / -12.488 | +0.259 / -0.294 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV4.yaml) | — | 保留 1×4 分块和每头 top-4 + 自身块的预算，将所有头共用的输入均值路由改成每个头从投影 Q/K 单独选块。 [源码](../ultralytics/nn/extra_modules/aifi_block_sparse_v4.py) |
| [HSB-P4BlockSparse](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-HSB-P4BlockSparse/results.csv) · [走势](#运行-059) | e21 | e21 | 19.422 / 32.668 / 46.666 / 32.071 | 19.422 / 32.668 / 46.666 / 32.071 | 32.668@e21 | 14.490 | +0.119 / -0.282 | -12.521 / -12.767 | +0.347 / -0.231 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-HSB-P4BlockSparse.yaml) | — | P5 保留 BlockSparse，额外在投影后的 P4 上做条带块稀疏注意力和 FFN；`anchor_grid=0`，没有 P5 锚读取。 [源码](../ultralytics/nn/extra_modules/aifi_hetero_scale.py) |
| [AIFI-BlockSparseV19](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV19/results.csv) · [走势](#运行-060) | e20 | e20 | 18.871 / 31.942 / 45.324 / 32.270 | 18.871 / 31.942 / 45.324 / 32.270 | 31.942@e20 | 13.751 | -0.038 / -0.407 | -13.072 / -13.318 | +0.345 / -0.250 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV19.yaml) | — | 给块均值路由增加恒等初始化的共享线性变换，用路由分数偏置与辅助负载均衡项引导选块；默认固定预算。 [源码](../ultralytics/nn/extra_modules/aifi_block_sparse_v19.py) |
| [AIFI-BlockSparseV11](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV11/results.csv) · [走势](#运行-061) | e19 | e19 | 18.714 / 31.863 / 43.560 / 31.942 | 18.714 / 31.863 / 43.560 / 31.942 | 31.863@e19 | 13.575 | +0.160 / -0.203 | -13.229 / -13.475 | +0.556 / -0.042 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV11.yaml) | — | P5 保留原版 BlockSparse，P4 增设 gather 版稀疏 AIFI。P4 每块保留自身及最多 8 个其它块，再进入后续融合。 [源码](../ultralytics/nn/extra_modules/aifi_block_sparse_v11.py) |
| [AIFI-BlockSparseV18](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV18/results.csv) · [走势](#运行-062) | e17 | e17 | 17.914 / 30.489 / 42.916 / 30.965 | 17.914 / 30.489 / 42.916 / 30.965 | 30.489@e17 | 12.978 | +0.313 / -0.389 | -14.029 / -14.275 | +0.562 / -0.080 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV18.yaml) | — | 原版 P5 自注意力之外，让 P5 查询经块路由从 P4 读 K/V；共享注意力投影，零初始化单门控制跨尺度增量。 [源码](../ultralytics/nn/extra_modules/aifi_block_sparse_v18.py) |
| [AIFI-DHCFFN](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-DHCFFN/results.csv) · [走势](#运行-063) | e18 | e18 | 17.773 / 31.129 / 44.635 / 31.456 | 17.773 / 31.129 / 44.635 / 31.456 | 31.129@e18 | 12.573 | -0.358 / -0.731 | -14.170 / -14.416 | -0.012 / -0.629 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DHCFFN.yaml) | — | 在原 FFN 增加低秩可变形分支；同一 1×4 条带块共享 3×3 的采样偏移，通过零初始化 `a2` 注入。 [源码](../ultralytics/nn/extra_modules/aifi_dhc_ffn.py) |
| [AIFI-ContextCluster](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-ContextCluster/results.csv) · [走势](#运行-064) | e16 | e16 | 17.185 / 30.055 / 43.913 / 30.878 | 17.185 / 30.055 / 43.913 / 30.878 | 30.055@e16 | 12.110 | +0.036 / -0.749 | -14.758 / -15.004 | +0.026 / -0.614 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_ContextCluster.yaml) | — | 用 64 个可学习中心对 P5 token 反复软分配、更新中心，在中心间交换信息后广播回原网格。 [源码](../ultralytics/nn/extra_modules/aifi_context_cluster.py) |
| [AIFI-BlockSparseV7](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV7/results.csv) · [走势](#运行-065) | e12 | e12 | 16.011 / 27.699 / 41.807 / 28.900 | 16.011 / 27.699 / 41.807 / 28.900 | 27.699@e12 | 10.979 | +0.266 / -0.349 | -15.932 / -16.178 | +0.364 / -0.386 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV7.yaml) | — | 保留选中块的原版注意力，增加对全图块均值 K/V 的粗粒度注意力；共用投影，由单个零初始化标量注入。 [源码](../ultralytics/nn/extra_modules/aifi_block_sparse_v7.py) |
| [AIFI-BlockSparseV12](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV12/results.csv) · [走势](#运行-066) | e12 | e12 | 15.404 / 27.466 / 39.815 / 28.392 | 15.404 / 27.466 / 39.815 / 28.392 | 27.466@e12 | 10.379 | -0.341 / -0.956 | -16.539 / -16.785 | -0.261 / -1.010 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV12.yaml) | — | 将固定 top-4 换成按块相似度 softmax 的累计概率选择，使用温度、最小/最大块数和强制自身块；用 gather 计算选中 K/V。 [源码](../ultralytics/nn/extra_modules/aifi_block_sparse_v12.py) |
| [HSB-P4Anchor](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-HSB-P4Anchor/results.csv) · [走势](#运行-067) | e5 | e5 | 9.821 / 17.982 / 30.559 / 20.481 | 9.821 / 17.982 / 30.559 / 20.481 | 17.982@e5 | 5.429 | -0.243 / -1.074 | -22.122 / -22.368 | -0.486 / -1.315 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-HSB-P4Anchor.yaml) | — | P5 保留 BlockSparse，P4 增加带零初始化残差缩放的块稀疏交互，并通过独立门读取 5×5 池化得到的 25 个 P5 摘要锚。 [源码](../ultralytics/nn/extra_modules/aifi_hetero_scale.py) |

### 损失、匹配与训练监督（37 组）

| 运行 · CSV | 末轮 | 峰轮 | 峰轮 AP / AP50 / P / R | 末轮 AP / AP50 / P / R | 独立 AP50 峰值 | 末20 AP 均值 | 同预算峰值 ΔB / ΔS | 历史峰值 ΔB / ΔS | 同轮末窗 ΔB / ΔS | YAML query×层 | 本地权重 / args |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [DSAW-v4](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-DSAW-v4/results.csv) · [走势](#运行-068) | e315 | e309 | 32.046 / 51.713 / 63.724 / 50.759 | 31.930 / 51.400 / 63.269 / 50.628 | 51.713@e309 | 31.897 | +0.103 / -0.143 | +0.103 / -0.143 | +0.334 / +0.079 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v4.yaml) | [best.pt](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-DSAW-v4/weights/best.pt) · [last.pt](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-DSAW-v4/weights/last.pt) |
| [DSAW-v4-Edge](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-DSAW-v4-Edge/results.csv) · [走势](#运行-069) | e350（41 条） | e310 | 32.020 / 51.746 / 63.982 / 50.541 | 31.854 / 51.363 / 64.178 / 50.286 | 51.746@e310 | 31.833 | +0.114 / +0.018 | +0.077 / -0.169 | +0.053 / -0.027 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v4-Edge.yaml) | [best.pt（v4）](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-DSAW-v4-Edge/weights/best.pt) · [last.pt](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-DSAW-v4-Edge/weights/last.pt) |
| [DSAW-CandidateFocus](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-CandidateFocus/results.csv) · [走势](#运行-070) | e299 | e208 | 31.938 / 51.374 / 63.961 / 49.560 | 31.708 / 51.075 / 63.426 / 49.866 | 51.385@e198 | 31.694 | -0.005 / -0.251 | -0.005 / -0.251 | -0.000 / -0.335 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-CandidateFocus.yaml) | — |
| [MGIoU-HBB-IoUScale](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-MGIoU-HBB-IoUScale/results.csv) · [走势](#运行-071) | e322 | e281 | 31.879 / 51.259 / 64.319 / 50.070 | 31.503 / 50.727 / 63.080 / 49.710 | 51.313@e292 | 31.587 | -0.064 / -0.310 | -0.064 / -0.310 | -0.035 / -0.252 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-MGIoU-HBB-IoUScale.yaml) | — |
| [InnerInterpIoU](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-InnerInterpIoU/results.csv) · [走势](#运行-072) | e299 | e280 | 31.870 / 51.153 / 64.158 / 49.447 | 31.694 / 50.979 / 63.271 / 49.805 | 51.172@e281 | 31.724 | -0.073 / -0.319 | -0.073 / -0.319 | -0.031 / -0.366 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-InnerInterpIoU.yaml) | — |
| [JitteringIoU](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-JitteringIoU/results.csv) · [走势](#运行-073) | e343 | e320 | 31.760 / 51.402 / 64.404 / 50.188 | 31.452 / 51.113 / 64.345 / 50.086 | 51.402@e320 | 31.595 | -0.183 / -0.429 | -0.183 / -0.429 | -0.152 / -0.338 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-JitteringIoU.yaml) | — |
| [DSAW-v7](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-DSAW-v7/results.csv) · [走势](#运行-074) | e280 | e259 | 31.745 / 51.294 / 63.834 / 49.191 | 31.401 / 50.935 / 63.386 / 49.532 | 51.294@e259 | 31.532 | -0.198 / -0.417 | -0.198 / -0.444 | -0.222 / -0.478 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v7.yaml) | — |
| [SQA](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SQA/results.csv) · [走势](#运行-075) | e295 | e289 | 31.741 / 50.920 / 62.407 / 50.291 | 31.617 / 50.760 / 62.393 / 50.274 | 50.933@e282 | 31.643 | -0.202 / -0.421 | -0.202 / -0.448 | -0.081 / -0.311 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SQA.yaml) | [best.pt](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SQA/best.pt) |
| [NeighborOverlap](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-NeighborOverlap/results.csv) · [走势](#运行-076) | e350 | e308 | 31.662 / 51.031 / 63.125 / 50.131 | 31.357 / 50.684 / 62.083 / 50.232 | 51.059@e342 | 31.491 | -0.281 / -0.527 | -0.281 / -0.527 | -0.335 / -0.415 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-NeighborOverlap.yaml) | — |
| [DSAW-v4-IoUOnly](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v4-IoUOnly/results.csv) · [走势](#运行-077) | e261 | e238 | 31.449 / 51.069 / 63.989 / 49.574 | 31.333 / 50.751 / 64.017 / 49.567 | 51.069@e238 | 31.270 | -0.359 / -0.713 | -0.494 / -0.740 | -0.447 / -0.667 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v4-IoUOnly.yaml) | [last.pt](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v4-IoUOnly/last.pt) |
| [WHRatioAux](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-WHRatioAux/results.csv) · [走势](#运行-078) | e234 | e216 | 31.376 / 50.808 / 62.867 / 50.021 | 31.192 / 50.425 / 62.570 / 49.472 | 50.832@e218 | 31.256 | -0.248 / -0.647 | -0.567 / -0.813 | -0.211 / -0.735 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-WHRatioAux.yaml) | [best.pt](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-WHRatioAux/best.pt) |
| [GCD](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-GCD/results.csv) · [走势](#运行-079) | e207 | e198 | 31.182 / 50.762 / 63.048 / 48.926 | 30.875 / 50.326 / 62.684 / 48.549 | 50.762@e198 | 31.067 | -0.279 / -0.675 | -0.761 / -1.007 | -0.301 / -0.715 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-GCD.yaml) | [last.pt](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-GCD/last.pt) |
| [CrossLayerBoxDistill](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-CrossLayerBoxDistill/results.csv) · [走势](#运行-080) | e171 | e162 | 31.017 / 50.352 / 63.191 / 48.875 | 30.984 / 50.297 / 63.139 / 48.994 | 50.352@e162 | 30.918 | +0.025 / -0.527 | -0.926 / -1.172 | +0.139 / -0.493 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-CrossLayerBoxDistill.yaml) | [best.pt](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-CrossLayerBoxDistill/best.pt) |
| [ShapeIoU](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-ShapeIoU/results.csv) · [走势](#运行-081) | e160 | e155 | 30.966 / 50.192 / 62.901 / 48.384 | 30.801 / 49.960 / 62.411 / 48.096 | 50.227@e151 | 30.807 | -0.026 / -0.565 | -0.977 / -1.223 | +0.148 / -0.582 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-ShapeIoU.yaml) | — |
| [MGIoU-HBB-X2](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-MGIoU-HBB-X2/results.csv) · [走势](#运行-082) | e140 | e140 | 30.764 / 49.928 / 62.483 / 47.366 | 30.764 / 49.928 / 62.483 / 47.366 | 49.978@e136 | 30.514 | +0.256 / -0.398 | -1.179 / -1.425 | +0.286 / -0.375 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-MGIoU-HBB-X2.yaml) | — |
| [BQG-VFL](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-BQG-VFL/results.csv) · [走势](#运行-083) | e160 | e160 | 30.055 / 49.098 / 61.930 / 47.643 | 30.055 / 49.098 / 61.930 / 47.643 | 49.098@e160 | 29.864 | -0.937 / -1.476 | -1.888 / -2.134 | -0.821 / -1.552 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-BQG-VFL.yaml) | — |
| [DSAW](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-DSAW/results.csv) · [走势](#运行-084) | e75 | e75 | 28.242 / 46.029 / 59.721 / 44.106 | 28.242 / 46.029 / 59.721 / 44.106 | 46.029@e75 | 27.404 | +0.367 / -0.311 | -3.701 / -3.947 | +0.175 / -0.407 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW.yaml) | — |
| [DSAW-v4-IoUOnly-TCR](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v4-IoUOnly-TCR/results.csv) · [走势](#运行-085) | e73 | e73 | 28.136 / 45.579 / 59.668 / 43.380 | 28.136 / 45.579 / 59.668 / 43.380 | 45.579@e73 | 27.561 | +0.361 / -0.239 | -3.807 / -4.053 | +0.471 / -0.083 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v4-IoUOnly-TCR.yaml) | — |
| [MGIoU-HBB](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-MGIoU-HBB/results.csv) · [走势](#运行-086) | e72 | e72 | 27.591 / 46.133 / 58.612 / 44.020 | 27.591 / 46.133 / 58.612 / 44.020 | 46.133@e72 | 26.960 | -0.180 / -0.754 | -4.352 / -4.598 | -0.053 / -0.595 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-MGIoU-HBB.yaml) | [last.pt](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-MGIoU-HBB/last.pt) |
| [X078-SizeQ](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X078-SizeQ/results.csv) · [走势](#运行-087) | e74 | e74 | 27.304 / 45.442 / 59.498 / 44.405 | 27.304 / 45.442 / 59.498 / 44.405 | 45.442@e74 | 26.563 | -0.471 / -1.154 | -4.639 / -4.885 | -0.581 / -1.146 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X078-SizeQ.yaml) | — |
| [FocalerInterpIoU](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-FocalerInterpIoU/results.csv) · [走势](#运行-088) | e54 | e54 | 25.362 / 42.211 / 55.204 / 40.559 | 25.362 / 42.211 / 55.204 / 40.559 | 42.211@e54 | 23.951 | -0.634 / -1.093 | -6.581 / -6.827 | -0.707 / -1.341 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-FocalerInterpIoU.yaml) | — |
| [DSAW-v5](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-DSAW-v5/results.csv) · [走势](#运行-089) | e45 | e45 | 25.210 / 41.783 / 55.924 / 40.244 | 25.210 / 41.783 / 55.924 / 40.244 | 41.783@e45 | 23.290 | +0.517 / -0.333 | -6.733 / -6.979 | +0.338 / -0.479 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v5.yaml) | — |
| [VBGK](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-VBGK/results.csv) · [走势](#运行-090) | e51 | e51 | 24.619 / 41.003 / 53.689 / 41.166 | 24.619 / 41.003 / 53.689 / 41.166 | 41.003@e51 | 23.110 | -0.994 / -1.629 | -7.324 / -7.570 | -0.991 / -1.713 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-VBGK.yaml) | [last.pt](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-VBGK/last.pt) |
| [PEQVFL](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-PEQVFL/results.csv) · [走势](#运行-091) | e45 | e45 | 23.816 / 40.428 / 54.801 / 38.639 | 23.816 / 40.428 / 54.801 / 38.639 | 40.428@e45 | 22.232 | -0.877 / -1.727 | -8.127 / -8.373 | -0.802 / -1.619 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-PEQVFL.yaml) | — |
| [SDLoss](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SDLoss/results.csv) · [走势](#运行-092) | e34 | e34 | 23.213 / 38.661 / 53.552 / 36.918 | 23.213 / 38.661 / 53.552 / 36.918 | 38.661@e34 | 20.521 | +0.287 / -0.406 | -8.730 / -8.976 | +0.218 / -0.334 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SDLoss.yaml) | — |
| [InnerInterpIoUDSAW3](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-InnerInterpIoUDSAW3/results.csv) · [走势](#运行-093) | e33 | e33 | 22.627 / 38.253 / 52.290 / 36.462 | 22.627 / 38.253 / 52.290 / 36.462 | 38.253@e33 | 19.960 | -0.081 / -0.729 | -9.316 / -9.562 | -0.052 / -0.585 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-InnerInterpIoUDSAW3.yaml) | — |
| [DSAW-v4-GIOU](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v4-GIOU/results.csv) · [走势](#运行-094) | e36 | e36 | 22.545 / 38.610 / 53.121 / 37.438 | 22.545 / 38.610 / 53.121 / 37.438 | 38.610@e36 | 20.211 | -0.828 / -1.456 | -9.398 / -9.644 | -0.723 / -1.299 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v4-GIoU.yaml) | — |
| [DSAW-v2](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-DSAW-v2/results.csv) · [走势](#运行-095) | e29 | e29 | 21.968 / 36.779 / 51.045 / 35.603 | 21.968 / 36.779 / 51.045 / 35.603 | 36.779@e29 | 18.807 | +0.161 / -0.370 | -9.975 / -10.221 | +0.181 / -0.283 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v2.yaml) | — |
| [ASIoUInnerIoU](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-ASIoUInnerIoU/results.csv) · [走势](#运行-096) | e29 | e29 | 21.589 / 36.202 / 49.301 / 34.970 | 21.589 / 36.202 / 49.301 / 34.970 | 36.202@e29 | 18.830 | -0.218 / -0.749 | -10.354 / -10.600 | -0.177 / -0.641 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-ASIoUInnerIoU.yaml) | — |
| [GBC](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-GBC/results.csv) · [走势](#运行-097) | e38 | e38 | 20.879 / 34.989 / 51.677 / 34.572 | 20.879 / 34.989 / 51.677 / 34.572 | 34.989@e38 | 19.261 | -2.650 / -3.471 | -11.064 / -11.310 | -2.641 / -3.271 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-GBC.yaml) | — |
| [MGIoU-HBB-X4](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-MGIoU-HBB-X4/results.csv) · [走势](#运行-098) | e27 | e27 | 20.257 / 35.162 / 49.012 / 34.133 | 20.257 / 35.162 / 49.012 / 34.133 | 35.162@e27 | 17.305 | -0.880 / -1.372 | -11.686 / -11.932 | -0.776 / -1.217 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-MGIoU-HBB-X4.yaml) | — |
| [InterpIoU](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-InterpIoU/results.csv) · [走势](#运行-099) | e22 | e22 | 19.903 / 33.228 / 47.373 / 31.738 | 19.903 / 33.228 / 47.373 / 31.738 | 33.228@e22 | 15.319 | +0.288 / -0.092 | -12.040 / -12.286 | +0.411 / -0.143 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-InterpIoU.yaml) | — |
| [TSL](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-TSL/results.csv) · [走势](#运行-100) | e28 | e28 | 15.235 / 26.575 / 40.607 / 28.160 | 15.235 / 26.575 / 40.607 / 28.160 | 26.575@e28 | 12.819 | -6.300 / -6.741 | -16.708 / -16.954 | -5.807 / -6.254 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-TSL.yaml) | — |
| [SUAL-B](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SUAL-B/results.csv) · [走势](#运行-101) | e18 | e18 | 13.984 / 24.336 / 37.841 / 25.655 | 13.984 / 24.336 / 37.841 / 25.655 | 24.336@e18 | 9.746 | -4.147 / -4.520 | -17.959 / -18.205 | -3.593 / -4.210 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SUAL-B.yaml) | — |
| [SRMAL](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-SRMAL/results.csv) · [走势](#运行-102) | e13 | e13 | 11.476 / 20.061 / 32.836 / 22.315 | 11.476 / 20.061 / 32.836 / 22.315 | 20.061@e13 | 7.044 | -4.582 / -5.287 | -20.467 / -20.713 | -4.554 / -5.189 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SRMAL.yaml) | — |
| [DSAW-v6](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-DSAW-v6/results.csv) · [走势](#运行-103) | e5 | e5 | 9.595 / 18.422 / 34.050 / 19.844 | 9.595 / 18.422 / 34.050 / 19.844 | 18.422@e5 | 5.803 | -0.469 / -1.300 | -22.348 / -22.594 | -0.112 / -0.941 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v6.yaml) | — |
| [SUAL](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SUAL/results.csv) · [走势](#运行-104) | e3 | e1 | 0.000 / 0.000 / 0.000 / 0.002 | 0.000 / 0.000 / 0.000 / 0.002 | 0.000@e1 | 0.000 | -6.436 / -8.295 | -31.943 / -32.189 | -3.643 / -4.471 | [300×3](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SUAL.yaml) | — |

### 解码器与 Query（16 组）

| 运行 · CSV | 末轮 | 峰轮 | 峰轮 AP / AP50 / P / R | 末轮 AP / AP50 / P / R | 独立 AP50 峰值 | 末20 AP 均值 | 同预算峰值 ΔB / ΔS | 历史峰值 ΔB / ΔS | 同轮末窗 ΔB / ΔS | YAML query×层 | 本地权重 / args |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Decoder-P3EdgeRefine](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-Decoder-P3EdgeRefine/results.csv) · [走势](#运行-105) | e295 | e244 | 31.761 / 51.429 / 63.502 / 50.325 | 31.355 / 50.858 / 64.254 / 49.638 | 51.476@e243 | 31.408 | -0.182 / -0.401 | -0.182 / -0.428 | -0.310 / -0.541 | [300×3 / P3EdgeRefine](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-P3EdgeRefine.yaml) | [last.pt](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-Decoder-P3EdgeRefine/last.pt) |
| [Decoder-P3EdgeRead-L23](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-P3EdgeRead-L23/results.csv) · [走势](#运行-106) | e350 | e341 | 31.436 / 51.112 / 63.283 / 50.477 | 31.339 / 50.908 / 63.881 / 50.051 | 51.112@e341 | 31.346 | -0.507 / -0.753 | -0.507 / -0.753 | -0.483 / -0.563 | [300×3 / P3EdgeRead](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-P3EdgeRead-L23.yaml) | [best.pt](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-P3EdgeRead-L23/weights/best.pt) · [last.pt](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-P3EdgeRead-L23/weights/last.pt) · [args](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-P3EdgeRead-L23/args.yaml) |
| [Decoder-RGCSAv2](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-Decoder-RGCSAv2/results.csv) · [走势](#运行-107) | e168 | e152 | 30.756 / 50.095 / 62.927 / 48.722 | 30.503 / 49.838 / 62.625 / 48.828 | 50.095@e152 | 30.654 | -0.236 / -0.788 | -1.187 / -1.433 | -0.247 / -0.854 | [300×3 / RGCSAV2](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-RGCSAv2.yaml) | — |
| [Decoder-RGCSA](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-Decoder-RGCSA/results.csv) · [走势](#运行-108) | e135 | e131 | 30.303 / 49.391 / 62.908 / 48.190 | 30.213 / 49.236 / 63.066 / 47.926 | 49.476@e126 | 30.129 | +0.008 / -0.714 | -1.640 / -1.886 | +0.034 / -0.622 | [300×3 / RGCSA](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-RGCSA.yaml) | [best.pt](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-Decoder-RGCSA/best.pt) |
| [FQRank](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-FQRank/results.csv) · [走势](#运行-109) | e136 | e136 | 29.934 / 48.606 / 61.427 / 47.112 | 29.934 / 48.606 / 61.427 / 47.112 | 48.658@e135 | 29.699 | -0.400 / -1.083 | -2.009 / -2.255 | -0.392 / -1.066 | [300×3 / FQRank](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-FQRank.yaml) | — |
| [CLDM](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-CLDM/results.csv) · [走势](#运行-110) | e128 | e127 | 29.810 / 48.565 / 61.769 / 46.716 | 29.781 / 48.490 / 61.232 / 46.738 | 48.565@e127 | 29.475 | -0.345 / -0.985 | -2.133 / -2.379 | -0.437 / -0.922 | [300×3 / CLDM](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-CLDM.yaml) | — |
| [Decoder-P2Proposal32](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-P2Proposal32/results.csv) · [走势](#运行-111) | e105 | e103 | 29.156 / 47.470 / 59.954 / 46.353 | 29.150 / 47.506 / 59.909 / 46.216 | 47.506@e105 | 28.870 | -0.287 / -1.151 | -2.787 / -3.033 | -0.137 / -0.970 | [300×3 / +32 P2](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-P2Proposal32.yaml) | [last.pt](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-P2Proposal32/last.pt) |
| [NSQ](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-NSQ/results.csv) · [走势](#运行-112) | e94 | e94 | 28.955 / 47.566 / 61.333 / 45.557 | 28.955 / 47.566 / 61.333 / 45.557 | 47.566@e94 | 28.497 | +0.164 / -0.532 | -2.988 / -3.234 | +0.064 / -0.552 | [300×3 / NSQ](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-NSQ.yaml) | — |
| [CGQS](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-CGQS/results.csv) · [走势](#运行-113) | e77 | e76 | 27.408 / 45.548 / 60.319 / 43.921 | 27.391 / 45.531 / 60.709 / 43.836 | 45.548@e76 | 26.727 | -0.574 / -1.145 | -4.535 / -4.781 | -0.573 / -1.155 | [300×3 / CGQS](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-CGQS.yaml) | [last.pt](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-CGQS/weights/last.pt) |
| [QuerySupplementDecode](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-QuerySupplementDecode/results.csv) · [走势](#运行-114) | e66 | e66 | 26.646 / 44.671 / 59.220 / 42.535 | 26.646 / 44.671 / 59.220 / 42.535 | 44.671@e66 | 25.688 | -0.621 / -1.159 | -5.297 / -5.543 | -0.583 / -1.087 | [300×3 / QuerySupplement](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-QuerySupplementDecode.yaml) | — |
| [Decoder-FSGSA](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-Decoder-FSGSA/results.csv) · [走势](#运行-115) | e54 | e54 | 25.983 / 42.634 / 56.377 / 41.335 | 25.983 / 42.634 / 56.377 / 41.335 | 42.634@e54 | 24.790 | -0.013 / -0.472 | -5.960 / -6.206 | +0.087 / -0.547 | [300×3 / FSGSA](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-FSGSA.yaml) | — |
| [Decoder-PCSSA](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-PCSSA/results.csv) · [走势](#运行-116) | e33 | e33 | 22.365 / 37.486 / 52.924 / 36.875 | 22.365 / 37.486 / 52.924 / 36.875 | 37.486@e33 | 19.778 | -0.343 / -0.991 | -9.578 / -9.824 | -0.272 / -0.805 | [300×3 / PCSSA](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-PCSSA.yaml) | — |
| [Decoder-CIR](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-CIR/results.csv) · [走势](#运行-117) | e31 | e31 | 22.221 / 37.281 / 50.980 / 36.389 | 22.221 / 37.281 / 50.980 / 36.389 | 37.281@e31 | 19.383 | -0.041 / -0.640 | -9.722 / -9.968 | +0.069 / -0.429 | [300×3 / CIR](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-CIR.yaml) | — |
| [AGGQA](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AGGQA/results.csv) · [走势](#运行-118) | e23 | e23 | 19.344 / 33.494 / 49.262 / 32.854 | 19.344 / 33.494 / 49.262 / 32.854 | 33.494@e23 | 15.207 | -0.649 / -1.112 | -12.599 / -12.845 | -0.678 / -1.207 | [300×3 / AGGQA](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AGGQA.yaml) | — |
| [SGM](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-SGM/results.csv) · [走势](#运行-119) | e29 | e29 | 18.006 / 32.147 / 45.222 / 32.020 | 18.006 / 32.147 / 45.222 / 32.020 | 32.147@e29 | 14.899 | -3.801 / -4.332 | -13.937 / -14.183 | -3.770 / -4.234 | [300×3 / SGM](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SGM.yaml) | — |
| [QGA](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-QGA/results.csv) · [走势](#运行-120) | e13 | e13 | 15.857 / 28.185 / 40.924 / 28.876 | 15.857 / 28.185 / 40.924 / 28.876 | 28.185@e13 | 11.018 | -0.201 / -0.906 | -16.086 / -16.332 | -0.123 / -0.757 | [300×3 / QGA](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-QGA.yaml) | — |



### 同预算结论

- AIFI 中，B/S/P3Subcell 都有满 350 轮曲线。P3Subcell 峰值 31.979%，比 B 高 0.036 pp，末 20 均值和末窗均落后。P5RoutedP3 未到相同总预算，e295 末窗比 S 低 0.184 pp。BlockSparse V2–V19 已训练的 16 个编号版本均未达到 S 的历史峰值，V10/V13 暂无曲线。
- 损失中，DSAW-v4 在外部 CSV 的 e306–315 末窗超过同轮 S 0.079 pp，历史延长至 e343 后的末轮为 31.802%。IoUOnly、JitteringIoU、InnerInterpIoU、MGIoU-HBB-IoUScale 的峰值均低于 B。现有结果支持拆分 v4 的机制，再决定是否更换几何项。
- 解码器中，P3EdgeRead-L23 350 轮峰值 31.436%；P3EdgeRefine 295 轮峰值 31.761%。P2Proposal32 已观察 105 轮，纯增加细尺度 proposal 的这次实现未改善同轮表现。CGQS 与 RGCSA 的消融是固定权重干预，证据主要用于检查各自的排序和偏置。

### 相关对照与续训

SQAv2-FT8 的 e1 AP 已达 30.329%，启动检查点和完整训练配置缺失，26 个微调轮次不参与冷启动同轮差值。其他五行是来源对照。

| 运行 · CSV | 末轮 | 峰轮 | 峰轮 AP / AP50 / P / R | 末轮 AP / AP50 / P / R | 独立 AP50 峰值 | 末20 AP 均值 | 同轮末窗 ΔB / ΔS | YAML query×层 | 本地权重 / args |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [rtdetr_r18_visdrone_baseline2](../runs/train/rtdetr_r18_visdrone_baseline2/results.csv) | e350 | e346 | 29.175 / 47.468 / 61.116 / 46.724 | 29.076 / 47.287 / 60.843 / 46.511 | 47.468@e346 | 29.075 | — / — | — | [best.pt](../runs/train/rtdetr_r18_visdrone_baseline2/weights/best.pt) · [last.pt](../runs/train/rtdetr_r18_visdrone_baseline2/weights/last.pt) · [args](../runs/train/rtdetr_r18_visdrone_baseline2/args.yaml) |
| [rtdetr_r18_visdrone_DSAWACGAv5](../runs/train/rtdetr_r18_visdrone_DSAWACGAv5/results.csv) | e350 | e334 | 30.642 / 49.670 / 62.205 / 48.683 | 30.493 / 49.658 / 62.901 / 48.729 | 49.687@e332 | 30.510 | — / — | — | [best.pt](../runs/train/rtdetr_r18_visdrone_DSAWACGAv5/weights/best.pt) · [last.pt](../runs/train/rtdetr_r18_visdrone_DSAWACGAv5/weights/last.pt) · [args](../runs/train/rtdetr_r18_visdrone_DSAWACGAv5/args.yaml) |
| [P2SPDOKMFSV7 单改](../runs/train/rtdetr-r18-P2SPDOKMFSV7/results.csv) | e350 | e257 | 30.363 / 48.907 / 62.520 / 47.946 | 30.075 / 48.695 / 62.184 / 47.943 | 48.971@e215 | 30.013 | — / — | — | [best.pt](../runs/train/rtdetr-r18-P2SPDOKMFSV7/weights/best.pt) · [last.pt](../runs/train/rtdetr-r18-P2SPDOKMFSV7/weights/last.pt) · [args](../runs/train/rtdetr-r18-P2SPDOKMFSV7/args.yaml) |
| [rtdetr_r18_visdrone_DSAWACGAv5_P2SPDOKMv2](../runs/train/rtdetr_r18_visdrone_DSAWACGAv5_P2SPDOKMv2/results.csv) | e350 | e337 | 30.782 / 50.584 / 64.442 / 48.545 | 30.589 / 50.280 / 63.842 / 49.012 | 50.590@e340 | 30.699 | — / — | — | [best.pt](../runs/train/rtdetr_r18_visdrone_DSAWACGAv5_P2SPDOKMv2/weights/best.pt) · [last.pt](../runs/train/rtdetr_r18_visdrone_DSAWACGAv5_P2SPDOKMv2/weights/last.pt) · [args](../runs/train/rtdetr_r18_visdrone_DSAWACGAv5_P2SPDOKMv2/args.yaml) |
| [rtdetr-r18-AIFI-BlockSparse](../runs/train/rtdetr-r18-AIFI-BlockSparse/results.csv) | e350 | e267 | 29.561 / 47.877 / 61.367 / 46.835 | 29.203 / 47.606 / 62.139 / 46.457 | 47.978@e285 | 29.285 | — / — | — | [best.pt](../runs/train/rtdetr-r18-AIFI-BlockSparse/weights/best.pt) · [last.pt](../runs/train/rtdetr-r18-AIFI-BlockSparse/weights/last.pt) · [args](../runs/train/rtdetr-r18-AIFI-BlockSparse/args.yaml) |
| [SQAv2-FT8](../runs/train/SQAv2-FT8/results.csv) | e26 | e1 | 30.329 / 49.413 / 62.271 / 49.294 | 30.248 / 48.785 / 61.256 / 48.924 | 49.413@e1 | 30.098 | — / — | — | — |

## 4. 权重、AP、Query 与阶段诊断

### 4.1 同协议复评与逐层指标

B/S 的训练日志峰值在 e265/e298。复评使用各自保留的 best。D1–D3 对应 JSON 中 L1–L3。每组的 AP、AP50、AP75、P、R、F1 来自项目评估，后列为每个 IoU 阈值的 AP。P、R、F1 分别是原生宏平均。

| 权重 | 阶段 | AP / AP50 / AP75 | P / R / F1 | 0.50 | 0.55 | 0.60 | 0.65 | 0.70 | 0.75 | 0.80 | 0.85 | 0.90 | 0.95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B best | Top-300 | 28.670 / 47.573 / 29.529 | 59.305 / 45.539 / 50.966 | 47.573 | 45.948 | 43.471 | 39.993 | 35.349 | 29.529 | 22.661 | 14.345 | 6.854 | 0.974 |
| B best | D1 | 30.601 / 49.512 / 31.911 | 61.984 / 47.678 / 53.363 | 49.512 | 47.909 | 45.694 | 42.235 | 37.871 | 31.911 | 24.890 | 16.904 | 7.837 | 1.244 |
| B best | D2 | 32.183 / 51.692 / 33.450 | 64.154 / 49.752 / 55.531 | 51.692 | 50.048 | 47.665 | 44.231 | 39.590 | 33.450 | 26.306 | 18.258 | 9.024 | 1.567 |
| B best | D3 | 31.943 / 51.459 / 33.051 | 64.154 / 50.287 / 55.861 | 51.459 | 49.686 | 47.329 | 43.927 | 39.270 | 33.051 | 26.044 | 17.839 | 9.094 | 1.732 |
| B last | Top-300 | 28.843 / 48.185 / 29.775 | 59.159 / 46.546 / 51.675 | 48.185 | 46.344 | 43.702 | 40.407 | 35.540 | 29.775 | 22.193 | 14.905 | 6.350 | 1.025 |
| B last | D1 | 30.803 / 50.038 / 32.044 | 62.102 / 48.423 / 53.972 | 50.038 | 48.390 | 45.886 | 42.347 | 37.998 | 32.044 | 24.910 | 17.067 | 7.832 | 1.518 |
| B last | D2 | 32.031 / 51.610 / 33.143 | 63.159 / 51.040 / 56.053 | 51.610 | 49.902 | 47.373 | 44.023 | 39.254 | 33.143 | 26.092 | 18.131 | 8.975 | 1.807 |
| B last | D3 | 31.906 / 51.367 / 32.926 | 63.806 / 50.429 / 55.852 | 51.367 | 49.646 | 47.172 | 43.840 | 39.244 | 32.926 | 26.026 | 18.120 | 8.914 | 1.803 |
| S best | Top-300 | 28.971 / 48.212 / 30.053 | 60.209 / 46.633 / 52.114 | 48.212 | 46.506 | 43.941 | 40.200 | 35.584 | 30.053 | 22.940 | 14.884 | 6.530 | 0.858 |
| S best | D1 | 31.293 / 50.514 / 32.582 | 63.294 / 48.572 / 54.548 | 50.514 | 48.977 | 46.502 | 43.193 | 38.580 | 32.582 | 25.330 | 17.653 | 8.370 | 1.225 |
| S best | D2 | 32.043 / 51.783 / 33.353 | 63.881 / 50.428 / 55.916 | 51.783 | 50.035 | 47.627 | 44.038 | 39.359 | 33.353 | 26.005 | 17.783 | 8.898 | 1.548 |
| S best | D3 | 32.188 / 51.683 / 33.548 | 63.901 / 50.755 / 56.202 | 51.683 | 49.989 | 47.622 | 44.058 | 39.644 | 33.548 | 26.289 | 18.253 | 9.079 | 1.718 |

| 权重 · JSON | 模型参数 | query / 图 | 解码层数 | P3 / P4 / P5 入选数 | 无效锚入选 |
| --- | --- | --- | --- | --- | --- |
| [B best](../runs/diagnostics/rtdetr_core_20261130/combined.json) | 17,612,100 | 300 | 3 | 115,849 / 48,022 / 529 | 0 |
| [B last](../runs/diagnostics/rtdetr_core_20261130/combined_last.json) | 17,612,100 | 300 | 3 | 113,872 / 50,063 / 465 | 0 |
| [S best](../runs/diagnostics/rtdetr_core_20261130/BlockSparse.json) | 17,612,100 | 300 | 3 | 113,871 / 50,047 / 482 | 0 |


### 4.2 Top-K、各尺度候选、解码分层与分组覆盖

下表每格为几何 R50 / R75 / R85 或同类 R50 / R75 / R85。阶段与分组表使用同协议 JSON。P3/P4/P5 单尺度候选之间可能覆盖同一 GT。短边分桶均限定在小目标中。全 548 图只有 3 张的 GT 数大于 300，纯数量容量为 99.912%。

| 阶段 | B 全部几何 | S 全部几何 | B 小目标几何 | S 小目标几何 | B 小目标同类 | S 小目标同类 |
| --- | --- | --- | --- | --- | --- | --- |
| 全候选 | 91.421 / 58.487 / 31.288 | 91.599 / 59.006 / 31.675 | 90.090 / 53.197 / 24.189 | 90.316 / 53.720 / 24.399 | 79.480 / 45.947 / 20.859 | 80.060 / 46.596 / 21.298 |
| Top-50 | 53.562 / 38.997 / 23.824 | 53.729 / 39.348 / 24.410 | 47.725 / 31.905 / 16.433 | 47.722 / 32.191 / 16.875 | 42.440 / 29.276 / 15.237 | 42.578 / 29.627 / 15.688 |
| Top-100 | 73.080 / 47.795 / 26.794 | 73.518 / 48.247 / 27.189 | 69.483 / 41.490 / 19.447 | 69.877 / 41.938 / 19.775 | 60.231 / 37.166 / 17.740 | 60.691 / 37.698 / 18.128 |
| Top-200 | 83.261 / 52.238 / 28.221 | 83.813 / 52.692 / 28.543 | 81.004 / 46.433 / 20.989 | 81.587 / 46.917 / 21.247 | 69.946 / 41.172 / 18.987 | 70.601 / 41.635 / 19.321 |
| Top-300 | 86.790 / 53.982 / 28.855 | 86.950 / 54.491 / 29.219 | 84.970 / 48.386 / 21.677 | 85.129 / 48.921 / 21.965 | 73.410 / 42.728 / 19.513 | 73.846 / 43.260 / 19.883 |
| D1 | 87.182 / 56.113 / 31.077 | 87.381 / 56.335 / 31.360 | 85.385 / 50.649 / 23.873 | 85.628 / 50.850 / 24.075 | 74.435 / 45.063 / 21.647 | 74.681 / 45.099 / 21.839 |
| D2 | 87.572 / 56.242 / 31.280 | 87.670 / 56.307 / 31.458 | 85.856 / 50.700 / 23.951 | 85.959 / 50.775 / 24.150 | 74.982 / 45.319 / 21.740 | 74.964 / 45.213 / 21.989 |
| D3 | 87.670 / 56.299 / 31.350 | 87.781 / 56.426 / 31.513 | 85.959 / 50.757 / 23.987 | 86.085 / 50.880 / 24.138 | 75.018 / 45.243 / 21.740 | 74.934 / 45.207 / 21.896 |
| P3 全候选 | 83.346 / 34.751 / 9.897 | 82.391 / 33.295 / 9.453 | 88.083 / 39.570 / 11.415 | 87.864 / 37.963 / 10.865 | 68.705 / 30.406 / 9.186 | 67.746 / 29.618 / 8.867 |
| P4 全候选 | 63.866 / 38.719 / 23.889 | 65.740 / 40.066 / 24.673 | 58.035 / 30.328 / 15.673 | 60.255 / 31.800 / 16.343 | 38.927 / 23.909 / 13.320 | 42.452 / 26.043 / 14.192 |
| P5 全候选 | 3.586 / 0.498 / 0.139 | 3.530 / 0.304 / 0.075 | 0.006 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 |
| P3 已选 | 56.880 / 24.624 / 7.425 | 55.130 / 23.378 / 6.951 | 65.454 / 28.573 / 8.618 | 63.486 / 27.127 / 8.068 | 53.645 / 24.742 / 7.707 | 51.538 / 23.416 / 7.160 |
| P4 已选 | 48.043 / 33.788 / 22.255 | 50.884 / 35.525 / 23.035 | 39.880 / 24.964 / 14.059 | 43.173 / 26.911 / 14.808 | 31.406 / 21.791 / 12.662 | 34.339 / 23.633 / 13.477 |
| P5 已选 | 0.142 / 0.093 / 0.054 | 0.144 / 0.085 / 0.039 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 |

| 权重 | 分组 | GT | 全池 R75 几何 / 同类 | Top-300 R75 几何 / 同类 | D1 R75 几何 / 同类 | D2 R75 几何 / 同类 | D3 R75 几何 / 同类 | D3 mean best IoU 几何 / 同类（%） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B best | 全体 | 38759 | 58.487 / 51.108 | 53.982 / 48.077 | 56.113 / 50.246 | 56.242 / 50.541 | 56.299 / 50.484 | 72.488 / 63.968 |
| B best | 小目标 | 33280 | 53.197 / 45.947 | 48.386 / 42.728 | 50.649 / 45.063 | 50.700 / 45.319 | 50.757 / 45.243 | 69.934 / 61.234 |
| B best | 小 · 短边 <8 px | 15220 | 32.464 / 27.378 | 29.264 / 25.296 | 31.669 / 27.740 | 31.491 / 27.852 | 31.465 / 27.674 | 61.645 / 52.746 |
| B best | 小 · 短边 8–<16 px | 11898 | 65.154 / 56.547 | 58.791 / 52.202 | 61.145 / 54.639 | 61.162 / 54.892 | 61.321 / 54.850 | 74.711 / 66.192 |
| B best | 小 · 短边 ≥16 px | 6162 | 81.321 / 71.340 | 75.527 / 67.494 | 77.264 / 69.361 | 77.945 / 69.977 | 78.010 / 70.091 | 81.183 / 72.626 |
| B best | 中 | 5349 | 90.578 / 82.427 | 87.998 / 80.632 | 89.306 / 81.698 | 89.923 / 82.221 | 89.979 / 82.296 | 87.956 / 80.536 |
| B best | 大 | 130 | 92.308 / 83.846 | 86.923 / 77.692 | 89.231 / 83.077 | 89.231 / 83.846 | 89.231 / 83.077 | 89.864 / 82.191 |
| B last | 全体 | 38759 | 59.230 / 51.645 | 54.591 / 48.482 | 56.568 / 50.551 | 56.389 / 50.644 | 56.402 / 50.468 | 72.696 / 64.028 |
| B last | 小目标 | 33280 | 54.038 / 46.653 | 49.053 / 43.242 | 51.193 / 45.508 | 50.934 / 45.511 | 50.901 / 45.279 | 70.202 / 61.380 |
| B last | 小 · 短边 <8 px | 15220 | 33.489 / 28.160 | 30.079 / 25.966 | 32.438 / 28.364 | 32.168 / 28.436 | 32.063 / 28.016 | 62.122 / 53.123 |
| B last | 小 · 短边 8–<16 px | 11898 | 66.196 / 57.136 | 59.439 / 52.513 | 61.388 / 54.749 | 61.052 / 54.732 | 61.027 / 54.589 | 74.855 / 66.224 |
| B last | 小 · 短边 ≥16 px | 6162 | 81.321 / 72.087 | 75.868 / 68.014 | 77.832 / 70.010 | 77.751 / 69.880 | 77.881 / 69.945 | 81.175 / 72.421 |
| B last | 中 | 5349 | 90.765 / 81.866 | 88.241 / 80.295 | 89.176 / 81.137 | 89.493 / 81.791 | 89.792 / 81.903 | 87.790 / 80.029 |
| B last | 大 | 130 | 90.769 / 86.154 | 87.692 / 80.769 | 90.769 / 83.077 | 90.769 / 83.077 | 90.769 / 85.385 | 90.254 / 83.705 |
| S best | 全体 | 38759 | 59.006 / 51.634 | 54.491 / 48.469 | 56.335 / 50.257 | 56.307 / 50.422 | 56.426 / 50.453 | 72.580 / 63.915 |
| S best | 小目标 | 33280 | 53.720 / 46.596 | 48.921 / 43.260 | 50.850 / 45.099 | 50.775 / 45.213 | 50.880 / 45.207 | 70.040 / 61.189 |
| S best | 小 · 短边 <8 px | 15220 | 33.035 / 27.832 | 29.632 / 25.696 | 31.557 / 27.536 | 31.459 / 27.470 | 31.380 / 27.359 | 61.608 / 52.476 |
| S best | 小 · 短边 8–<16 px | 11898 | 66.179 / 57.657 | 59.674 / 53.034 | 61.565 / 54.808 | 61.397 / 55.076 | 61.531 / 55.093 | 74.973 / 66.412 |
| S best | 小 · 短边 ≥16 px | 6162 | 80.753 / 71.584 | 75.803 / 67.770 | 77.816 / 69.734 | 77.978 / 69.994 | 78.481 / 70.204 | 81.345 / 72.625 |
| S best | 中 | 5349 | 91.120 / 82.314 | 88.353 / 80.165 | 89.587 / 81.511 | 89.792 / 81.959 | 89.979 / 82.184 | 87.920 / 80.335 |
| S best | 大 | 130 | 90.769 / 79.231 | 86.923 / 77.692 | 92.308 / 84.615 | 94.615 / 86.154 | 95.385 / 87.692 | 91.532 / 85.936 |

| B 的阶段变化 | 全体几何 | 全体同类 | 小目标几何 | 小目标同类 | 短边 <8 几何 | 短边 8–16 几何 |
| --- | --- | --- | --- | --- | --- | --- |
| pool_to_top | 0 / 1746 | 0 / 1175 | 0 / 1601 | 0 / 1071 | 0 / 487 | 0 / 757 |
| top_to_L1 | 2131 / 1305 | 2211 / 1370 | 2003 / 1250 | 2047 / 1270 | 987 / 621 | 767 / 487 |
| L1_to_L2 | 1443 / 1393 | 1456 / 1342 | 1355 / 1338 | 1340 / 1255 | 662 / 689 | 519 / 517 |
| L2_to_L3 | 764 / 742 | 848 / 870 | 727 / 708 | 768 / 793 | 365 / 369 | 270 / 251 |

上表阶段变化是 IoU75 达标的新增 / 跌破 GT 个数。已有独立脚本还统计选中锚中心覆盖、初始锚框、R10/R30 和逐图覆盖及 NMS/P3 偏置回放。两套预处理实现的结果有轻微数值差，差值应在单一脚本内计算。 [Query 选择对照和重排结果](../runs/diagnostics/query_selection_comparison.md) · [B 逐图覆盖](../runs/diagnostics/query_selection_baseline/per_image.csv) · [S 逐图覆盖](../runs/diagnostics/query_selection_blocksparse/per_image.csv)

<details>
<summary>独立 Query 脚本的中心覆盖和 R10/R30/R50/R75</summary>

| 权重 | 分组 | GT | 中心覆盖 全位置 / 已选 | 全候选 | 已选原始锚框 | 已选初始预测框 | 最终输出 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B | all | 38,759 | 90.111 / 81.509 | 99.770 / 97.951 / 91.416 / 58.492 | 69.269 / 25.437 / 7.351 / 0.501 | 97.139 / 94.120 / 86.780 / 53.993 | 97.294 / 94.481 / 87.654 / 56.276 |
| B | small | 33,280 | 88.483 / 78.531 | 99.733 / 97.617 / 90.084 / 53.206 | 64.246 / 15.328 / 2.692 / 0.084 | 96.734 / 93.281 / 84.958 / 48.395 | 96.911 / 93.705 / 85.941 / 50.733 |
| B | medium | 5,349 | 100.000 / 99.607 | 100.000 / 99.981 / 99.495 / 90.559 | 99.794 / 86.970 / 36.194 / 3.103 | 99.607 / 99.234 / 97.887 / 88.016 | 99.626 / 99.215 / 98.093 / 89.961 |
| B | large | 130 | 100.000 / 99.231 | 100.000 / 100.000 / 100.000 / 92.308 | 99.231 / 81.538 / 13.077 / 0.000 | 99.231 / 98.462 / 96.154 / 86.923 | 99.231 / 98.462 / 96.923 / 89.231 |
| S | all | 38,759 | 90.111 / 81.008 | 99.763 / 97.957 / 91.599 / 59.016 | 68.825 / 25.032 / 7.134 / 0.439 | 97.214 / 94.347 / 86.960 / 54.488 | 97.304 / 94.628 / 87.786 / 56.423 |
| S | small | 33,280 | 88.483 / 77.927 | 99.724 / 97.626 / 90.312 / 53.735 | 63.711 / 15.021 / 2.623 / 0.087 | 96.812 / 93.546 / 85.138 / 48.924 | 96.908 / 93.870 / 86.091 / 50.880 |
| S | medium | 5,349 | 100.000 / 99.738 | 100.000 / 99.963 / 99.420 / 91.101 | 99.907 / 85.941 / 34.960 / 2.636 | 99.663 / 99.215 / 98.056 / 88.316 | 99.720 / 99.234 / 98.056 / 89.961 |
| S | large | 130 | 100.000 / 99.231 | 100.000 / 100.000 / 99.231 / 90.769 | 99.231 / 81.538 / 16.923 / 0.000 | 99.231 / 99.231 / 96.923 / 86.923 | 99.231 / 99.231 / 99.231 / 95.385 |

</details>

### 4.3 全验证集专项检查点

指标用各产物原协议。全量小目标几何 R75 展示候选池 → Top-300 → 最终输出。同类 R75 是最终小目标。— 表示该产物缺该阶段。v4/Edge 的分组评估、SQA/WH 的预处理和 P3EdgeRefine 的面积忽略规则分别见各自 JSON。

| 检查点/消融 | 原协议 AP / AP50 / AP75 | P / R | 小目标 R75 池 / Top-300 / 末层 | 末层小目标同类 R75 |
| --- | --- | --- | --- | --- |
| [v4 e309](../runs/diagnostics/fsv7_dsaw_v4_best/probe.json) | 32.046 / 51.713 / 33.155 | 63.724 / 50.759 | 52.593 / 47.975 / 50.760 | 45.258 |
| [Edge e350](../runs/diagnostics/fsv7_dsaw_v4_best/edge_checkpoints.json) | 31.854 / 51.363 / 32.970 | 64.178 / 50.286 | 52.431 / 48.056 / 50.886 | 45.316 |
| [IoUOnly e150](../runs/diagnostics/fsv7_dsaw_v4_iou_only_e150/probe.json) | 30.702 / 49.954 / 31.447 | 62.798 / 47.981 | 50.240 / 46.187 / 49.005 | 43.459 |
| [IoUOnly last](../runs/diagnostics/fsv7_dsaw_iouonly_20261118/iouonly_last_val.json) | 31.333 / 50.750 / 32.295 | 64.017 / 49.567 | — | — |
| [FSV7 best（专项对照）](../runs/diagnostics/fsv7_sqa_wh_diagnosis_20261120/summary.json) | 31.939 / 51.444 / 33.052 | 64.134 / 50.275 | 53.206 / 48.395 / 50.733 | 45.222 |
| [SQA e289](../runs/diagnostics/fsv7_sqa_wh_diagnosis_20261120/summary.json) | 31.726 / 50.899 / 33.018 | 62.439 / 50.212 | 53.086 / 48.407 / 50.922 | 45.340 |
| [WHRatioAux e178](../runs/diagnostics/fsv7_sqa_wh_diagnosis_20261120/summary.json) | 31.063 / 50.457 / 31.934 | 62.674 / 49.394 | 51.734 / 47.139 / 49.805 | 44.432 |
| [CGQS e77 · joint](../runs/diagnostics/cgqs_epoch77/summary.json) | 27.390 / 45.529 / 27.691 | 60.707 / 43.835 | 46.202 / 42.305 / 44.850 | — |
| [CGQS e77 · class_only](../runs/diagnostics/cgqs_epoch77/summary.json) | 27.791 / 45.962 / 28.199 | 59.913 / 44.011 | 46.202 / 42.909 / 45.769 | — |
| [CGQS e77 · blend25](../runs/diagnostics/cgqs_epoch77/summary.json) | 27.780 / 45.940 / 28.178 | 59.983 / 44.035 | 46.202 / 42.942 / 45.721 | — |
| [RGCSA e115 · native](../runs/diagnostics/rgcsa_epoch115/summary.json) | 29.872 / 48.869 / 30.406 | 62.403 / 47.294 | — / — / 48.483 | — |
| [RGCSA e115 · clip4](../runs/diagnostics/rgcsa_epoch115/summary.json) | 29.506 / 48.216 / 30.053 | 62.429 / 46.444 | — / — / 48.068 | — |
| [RGCSA e115 · zero](../runs/diagnostics/rgcsa_epoch115/summary.json) | 26.848 / 44.021 / 27.336 | 58.626 / 42.002 | — / — / 45.346 | — |
| [P3EdgeRefine e120 · off](../runs/diagnostics/p3edgerefine_epoch120/summary.json) | 30.266 / 49.104 / 30.931 | 60.964 / 47.735 | — / 46.061 / 48.383 | 43.122 |
| [P3EdgeRefine e120 · half](../runs/diagnostics/p3edgerefine_epoch120/summary.json) | 30.279 / 49.115 / 30.937 | 60.959 / 47.731 | — / 46.061 / — | — |
| [P3EdgeRefine e120 · on](../runs/diagnostics/p3edgerefine_epoch120/summary.json) | 30.285 / 49.112 / 30.979 | 60.965 / 47.735 | — / 46.061 / 48.462 | 43.173 |

- SQA 在其专项协议中 AP75 近于同协议 B，小目标末层几何 R75 略高，整体 AP、AP50 和末层小目标几何 R50 下降。WHRatioAux 复评文件内标记 e178，训练 CSV 峰值在 e216，两个 AP 对应不同记录。
- CGQS e77 的 Top-300 集合平均重合 77.084%。纯分类排序相对 joint 的 AP +0.4003 pp，逐图配对 bootstrap 95% 区间 +0.312 到 +0.505 pp，区间只反映该验证集与权重。中心度和 IoU Pearson 为 0.633，仍需验证它和分类分数的合成位置。 [CGQS 诊断](../runs/diagnostics/cgqs_epoch77/report.md) · [配对 bootstrap](../runs/diagnostics/cgqs_epoch77/bootstrap.json)
- RGCSA e115 的 D2 几何偏置行标准差均值约 26.1，内容 logits 约 2.02，分布有极端行。已有权重直接裁到 ±4 或归零均下降，训练时控制上界仍需单独验证。 [RGCSA 原始数据](../runs/diagnostics/rgcsa_epoch115/summary.json)
- P3EdgeRefine e120 对 130,765/164,400 个 query 生效。单框最大边位移中位数 0.122 px、P95 0.461 px，分支开启直接贡献 AP +0.0184 pp / AP75 +0.0473 pp。固定最佳同类 query 的 7,822 个合资格小目标中，实际 142 个跨过 0.75，GT 指引且最多 0.5 px/边可使 4,680 个跨过。 [P3EdgeRefine 分析](../runs/diagnostics/p3edgerefine_epoch120/report.md) · [有界反事实](../runs/diagnostics/p3edgerefine_epoch120/oracle_headroom.json)
- 128 图 Query Swap 有 9,013 GT，替换候选的目标 IoU 中位 0.7526，脚本覆盖边际收益中位 0.2359。候选选择用 GT。QuerySupplementDecode 的单图冒烟 rank/decode 比例约 7.96% / 6.95%，触发两次 decoder 调用。正式 66 轮训练结果见总表。 [128 图替换探针](../runs/diagnostics/fsv7_query_swap/summary_128.json) · [训练路径冒烟](../runs/diagnostics/fsv7_query_supplement/verify_isolated.json)

| SQA/WH 专项复评 | 0.50 | 0.55 | 0.60 | 0.65 | 0.70 | 0.75 | 0.80 | 0.85 | 0.90 | 0.95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FSV7 | 51.444 | 49.670 | 47.324 | 43.922 | 39.265 | 33.052 | 26.041 | 17.846 | 9.092 | 1.731 |
| SQA | 50.899 | 49.373 | 46.910 | 43.510 | 38.788 | 33.018 | 26.095 | 17.904 | 9.049 | 1.712 |
| WHRatioAux | 50.457 | 48.647 | 46.096 | 42.537 | 37.987 | 31.934 | 25.435 | 17.490 | 8.612 | 1.431 |

### 4.4 逐类 AP、尺寸 AP、分数与损失诊断

同协议 B、S 每格为 AP / AP50 / AP75。专项列 v4、Edge 为 AP / AP50，SQA、WHRatioAux 为各自测试权重的 AP / AP50 / AP75。P3Subcell 来自随权重保存的 PR 图图例，精度 0.1 pp。各类别的数量与比例请一并阅读，特别是 bus 的验证 GT 为 251。

| 类别 | val GT | B | S | v4 e309 | Edge e350 | SQA e289 | WHRatioAux e178 | P3Subcell AP50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pedestrian | 8,844 | 30.096 / 60.352 / 25.290 | 30.266 / 60.195 / 26.151 | 30.364 / 60.541 | 30.232 / 60.553 | 29.934 / 59.653 / 25.684 | 28.969 / 58.270 / 24.776 | 60.2 |
| people | 5,125 | 23.008 / 52.935 / 15.585 | 22.996 / 52.629 / 15.231 | 22.894 / 52.764 | 22.569 / 52.308 | 22.881 / 52.175 / 15.871 | 22.288 / 51.400 / 15.148 | 53.1 |
| bicycle | 1,287 | 12.697 / 26.662 / 9.997 | 12.515 / 26.990 / 9.545 | 12.640 / 26.730 | 12.650 / 26.530 | 12.576 / 26.160 / 9.809 | 11.813 / 24.769 / 9.423 | 27.2 |
| car | 14,064 | 63.748 / 86.527 / 72.095 | 63.644 / 86.313 / 72.082 | 63.769 / 86.558 | 63.751 / 86.548 | 63.805 / 86.535 / 72.359 | 63.705 / 86.821 / 72.104 | 86.5 |
| van | 1,975 | 38.855 / 51.307 / 44.997 | 38.665 / 51.163 / 44.110 | 38.820 / 51.792 | 38.783 / 51.405 | 40.074 / 52.717 / 45.966 | 39.400 / 52.267 / 44.921 | 52.1 |
| truck | 750 | 28.883 / 43.244 / 31.236 | 30.169 / 44.130 / 34.520 | 28.847 / 42.643 | 29.199 / 43.736 | 28.722 / 42.231 / 31.975 | 27.666 / 41.735 / 30.231 | 44.3 |
| tricycle | 1,045 | 24.554 / 40.887 / 25.951 | 23.465 / 39.340 / 25.058 | 24.969 / 40.829 | 25.100 / 40.956 | 23.454 / 39.888 / 24.395 | 22.676 / 38.323 / 24.078 | 40.8 |
| awning-tricycle | 532 | 12.777 / 19.722 / 13.962 | 15.125 / 22.698 / 17.002 | 13.165 / 20.437 | 12.682 / 19.122 | 12.991 / 19.622 / 14.405 | 11.772 / 18.451 / 12.661 | 19.7 |
| bus | 251 | 52.431 / 69.312 / 62.906 | 52.616 / 69.238 / 63.621 | 52.298 / 69.890 | 51.223 / 67.734 | 50.051 / 65.510 / 60.333 | 50.692 / 69.025 / 58.880 | 68.5 |
| motor | 4,886 | 32.381 / 63.638 / 28.488 | 32.423 / 64.130 / 28.158 | 32.701 / 64.944 | 32.347 / 64.742 | 32.769 / 64.500 / 29.385 | 31.645 / 63.505 / 27.119 | 64.7 |

逐类各 IoU、TP 计数和阶段覆盖见各 JSON。 [B 阶段数据](../runs/diagnostics/rtdetr_core_20261130/combined.json) · [S 阶段数据](../runs/diagnostics/rtdetr_core_20261130/BlockSparse.json) · [P3Subcell PR 图](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P3Subcell/PR_curve.png)

| B 审计尺寸分组 | GT | 诊断 AP / AP50 / AP75 | 无几何 R75 框 | 有几何但无同类 | 有同类分数全 <.1 | 有同类且分数 ≥.1 |
| --- | --- | --- | --- | --- | --- | --- |
| 小目标 | 33,280 | 25.464 / 45.058 / 25.213 | 16,388 | 1,835 | 152 | 14,905 |
| 小 · 短边 <8 px | 15,220 | 14.357 / 31.927 / 9.929 | 10,431 | 577 | 35 | 4,177 |
| 小 · 短边 8–<16 px | 11,898 | 29.209 / 50.520 / 30.172 | 4,602 | 770 | 79 | 6,447 |
| 小 · 短边 ≥16 px | 6,162 | 34.151 / 54.623 / 37.555 | 1,355 | 488 | 38 | 4,281 |
| 中大合并 | 5,479 | 44.575 / 63.107 / 49.967 | 550 | 419 | 26 | 4,484 |

| B 分数段 | 预测数 | TP50 / TP75 | TP50 / TP75 占该段 % |
| --- | --- | --- | --- |
| 0.0-0.1 | 51,910 | 267 / 177 | 0.514 / 0.341 |
| 0.1-0.3 | 68,175 | 2637 / 1012 | 3.868 / 1.484 |
| 0.3-0.5 | 16,674 | 4374 / 1510 | 26.232 / 9.056 |
| 0.5-0.7 | 10,923 | 7083 / 3644 | 64.845 / 33.361 |
| 0.7-1.01 | 16,718 | 15323 / 13210 | 91.656 / 79.017 |

| 末层 B 反事实 | AP / AP50 / AP75 | ΔAP / ΔAP75（pp） |
| --- | --- | --- |
| native | 31.943 / 51.459 / 33.051 | +0.000 / +0.000 |
| center_0p5px | 32.603 / 51.464 / 34.393 | +0.661 / +1.342 |
| size_0p5px | 32.728 / 51.462 / 34.637 | +0.786 / +1.587 |
| edge_0p5px | 33.606 / 51.467 / 36.153 | +1.663 / +3.102 |
| GT_ranking_fixed_assignments | 38.798 / 57.265 / 42.209 | +6.855 / +9.158 |

- B 的原生 Hungarian 匹配有 38,725 对，平均 IoU 0.711，1,340 对 IoU=0，6,324 对 argmax 错类。SQA 的默认分类条件在该权重上命中 29,196 对（75.39%）。在满足诊断条件的同类跨图样本对中，people、bicycle、pedestrian 的质量排序反转率分别为 31.504%、29.503%、21.559%。
- 原生同类正确且 IoU≥0.5 的框，B 宽/高绝对误差中位为 0.773/1.352 px。带原权重的 L1 梯度范数占 L1+GIoU 两项范数之和，中位 7.552%，短边 <8 px 为 3.680%。这是匹配框输出 logit 局部梯度统计。
- 低重叠端需要核对梯度。现有合成探针中，IoU=0 时 v4 混合几何项的梯度约为纯 GIoU 的 1/8104，IoU≈0.25 的示例则约为 1.94 倍。这是合成框探针。B 的原生 val/cls 从中期改善后回升，损失值可作为追踪起点，类别切换或排序需要用输出回放确认。 [原生权重全部诊断](../runs/diagnostics/fsv7_weight_audit_20261118/report.md) · [合成梯度与 IoUOnly 分析](../runs/diagnostics/fsv7_dsaw_iouonly_20261118/analysis.md)
- 审计的 “GT IoU 替换分数” 与主诊断中 “固定类别和 TP 标记，按各 IoU 独立把 TP 排前” 是两种反事实。后者的 B 理想 AP75 为 44.649%，比实际高 11.598 pp。二者用于定位排序空间，实际训练的收益仍需复验。

### 4.5 D2/D3 框与分类分离

每格为 AP / AP50 / AP75。所有组合用同一权重和同一 query 槽位。第二表固定 D3 框，交叉搭配 argmax 类别和指定类别的概率。

| 权重 | D2 框+D2 分类 | D2 框+D3 分类 | D3 框+D2 分类 | D3 框+D3 分类 | D2→D3 类别切换 % |
| --- | --- | --- | --- | --- | --- |
| B | 32.183 / 51.692 / 33.450 | 31.839 / 51.417 / 33.021 | 32.262 / 51.709 / 33.510 | 31.943 / 51.459 / 33.051 | 11.816 |
| S | 32.043 / 51.783 / 33.353 | 31.999 / 51.630 / 33.221 | 32.208 / 51.802 / 33.570 | 32.188 / 51.683 / 33.548 | 12.184 |

| 权重 | D2 类+D2 分 | D2 类+D3 分 | D3 类+D2 分 | D3 类+D3 分 |
| --- | --- | --- | --- | --- |
| B | 32.262 / 51.709 / 33.510 | 32.192 / 51.643 / 33.338 | 32.030 / 51.597 / 33.200 | 31.943 / 51.459 / 33.051 |
| S | 32.208 / 51.802 / 33.570 | 32.136 / 51.689 / 33.460 | 32.232 / 51.790 / 33.600 | 32.188 / 51.683 / 33.548 |

B 固定 D3 框、保持 D3 概率来源且采用 D2 类别，AP 提高 0.249 pp。固定 D3 类别，仅采用 D2 对该类别的概率，提高 0.087 pp。两组操作存在交互。以两个分类输出为对照平均时，D3 框相对 D2 框对 B 平均贡献 +0.092 pp AP，D3 分类输出平均贡献 −0.332 pp AP。先测类别切换，再测同类分数排序。 [B 框类回放](../runs/diagnostics/rtdetr_core_20261130/combined_layer_replay.json) · [B 类别排序回放](../runs/diagnostics/rtdetr_core_20261130/combined_class_ranking_replay.json) · [S 框类回放](../runs/diagnostics/rtdetr_core_20261130/BlockSparse_layer_replay.json) · [S 类别排序回放](../runs/diagnostics/rtdetr_core_20261130/BlockSparse_class_ranking_replay.json)

## 5. 逐变体走势与历史判断

每条采样 AP、峰值和三个末段窗口从当前 CSV 重算。历史文字保留当时的判断及条件，轮次可能早于当前日志。

### 运行-001

**B · 基础版** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7/results.csv)

- **当前曲线（AP）：** e1 0.225% → e88 28.655% → e175 30.976% → e263 31.793% → e350 31.906%。峰值 e265 31.943%，AP50 峰值 e265 51.459%。
- **最近三个不重叠窗口：** e321–e330 均值 31.667%，ΔB/S +0.000 / -0.129 pp；e331–e340 均值 31.722%，ΔB/S +0.000 / -0.186 pp；e341–e350 均值 31.836%，ΔB/S +0.000 / -0.080 pp。
- **历史状态：** 350 轮双创新基线，作为同底座对照。

### 运行-002

**AIFI-BlockSparse** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse/results.csv)

- **当前曲线（AP）：** e1 0.688% → e88 29.231% → e175 31.511% → e263 32.118% → e350 31.884%。峰值 e298 32.189%，AP50 峰值 e264 51.815%。
- **最近三个不重叠窗口：** e321–e330 均值 31.796%，ΔB/S +0.129 / +0.000 pp；e331–e340 均值 31.908%，ΔB/S +0.186 / +0.000 pp；e341–e350 均值 31.916%，ΔB/S +0.080 / +0.000 pp。
- **历史状态：** 350 轮结构冠军。V1 同时改变块路由和位置编码注入，单机制收益仍需配对消融。

### 运行-003

**AIFI-P5RoutedP3** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P5RoutedP3/results.csv)

- **当前曲线（AP）：** e1 0.283% → e75 28.269% → e148 30.988% → e221 31.722% → e295 31.718%。峰值 e250 32.142%，AP50 峰值 e272 51.644%。
- **最近三个不重叠窗口：** e266–e275 均值 32.027%，ΔB/S +0.233 / -0.032 pp；e276–e285 均值 31.854%，ΔB/S +0.180 / -0.021 pp；e286–e295 均值 31.764%，ΔB/S +0.046 / -0.184 pp。
- **判定：** 值得复验。历史峰值距 S 仅 0.047 pp，e250 一度同轮反超 S，近三个窗口 ΔS 稳定在 −0.2 pp 以内并有多个领先轮；是本批最接近 S 的结构改动。
- **失败原因或未达标风险：** 尚未达标——峰值与末轮仍略低于 S。P3 独立查询与 P5 路由写回同时引入，无法归因；写回增益的取值没有日志。295 轮后 ΔS 在 −0.2 pp 平台，继续原样训练能否追平未知。
- **如何复核：** 续到 350 轮观察末段；或先跑“关闭 P3 支路（只留块稀疏 P5）”的单一变量版本，把剩余差距拆给 P3 写回。

### 运行-004

**AIFI-P3Subcell** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P3Subcell/results.csv)

- **当前曲线（AP）：** e1 0.618% → e88 29.084% → e175 31.228% → e263 31.849% → e350 31.399%。峰值 e259 31.979%，AP50 峰值 e259 51.702%。
- **最近三个不重叠窗口：** e321–e330 均值 31.614%，ΔB/S -0.052 / -0.182 pp；e331–e340 均值 31.571%，ΔB/S -0.151 / -0.337 pp；e341–e350 均值 31.465%，ΔB/S -0.371 / -0.452 pp。
- **判定：** 建议收档。历史峰值高于 B 且 e259 时几乎追平 S（−0.013 pp），但峰值后对两个基准都回落约 0.4–0.5 pp；作为 P3 子胞证据读出的留存结果。
- **失败原因或未达标风险：** 后段窗口走势转负而峰值在前段；没有描述子质量或子胞注意力权重的逐窗统计，无法判断是 P3 证据被上游表示变化稀释还是普通波动。单次运行不能把峰值差单独归给该模块。
- **如何复核：** 复验时保存 e259 附近检查点做描述子消融（只留对比、只留差分）；按目标尺寸记录子胞注意力的分布。

### 运行-005

**AIFI-LASER** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-LASER/results.csv)

- **当前曲线（AP）：** e1 0.361% → e69 27.810% → e137 30.629% → e205 31.497% → e273 31.493%。峰值 e232 31.736%，AP50 峰值 e232 51.275%。
- **最近三个不重叠窗口：** e244–e253 均值 31.614%，ΔB/S +0.004 / -0.336 pp；e254–e263 均值 31.599%，ΔB/S -0.154 / -0.387 pp；e264–e273 均值 31.604%，ΔB/S -0.230 / -0.477 pp。
- **判定：** 建议收档。273 轮仍没有超过 B 的历史峰值，最近窗口也落后 S。
- **失败原因或未达标风险：** 对数域聚合更偏重高值键，高响应可能来自目标也可能来自强背景；它不排除无关块。第 232 轮出现较高单点峰值，但后期没有维持；没有证据表明继续原配置能稳定反超。
- **如何复核：** 固定权重设门为零，并以少量样本追踪最主导的值来源；只在精度或效率出现可重复收益时扩跑。

### 运行-006

**AIFI-AgentAttentionV2** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-AgentAttentionV2/results.csv)

- **当前曲线（AP）：** e1 0.797% → e81 28.684% → e161 31.222% → e240 31.447% → e320 31.427%。峰值 e303 31.654%，AP50 峰值 e303 51.234%。
- **最近三个不重叠窗口：** e291–e300 均值 31.465%，ΔB/S -0.244 / -0.596 pp；e301–e310 均值 31.547%，ΔB/S -0.104 / -0.453 pp；e311–e320 均值 31.422%，ΔB/S -0.166 / -0.378 pp。
- **判定：** 建议收档。320 轮已近完整预算，峰值及近期趋势仍低于 BlockSparse。
- **失败原因或未达标风险：** 修订缓解了 V1 的低维瓶颈，近期也更接近基准，但全局消息仍须经过 agent 中转。局部卷积恢复邻域响应，未必补得回多个远处相似小目标需要的精细对应；这属于机制推断，暂无逐目标映射证据。
- **如何复核：** 固定 Q/K、V 和 DWConv，只改变 agent 数，比较小目标 top-k 召回与推理开销；没有效率收益就不为 AP 再长训。

### 运行-007

**AIFI-PRepBN** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-PRepBN/results.csv)

- **当前曲线（AP）：** e1 0.770% → e67 27.802% → e133 30.774% → e200 31.378% → e266 31.539%。峰值 e261 31.628%，AP50 峰值 e250 51.220%。
- **最近三个不重叠窗口：** e237–e246 均值 31.446%，ΔB/S -0.079 / -0.567 pp；e247–e256 均值 31.554%，ΔB/S -0.137 / -0.387 pp；e257–e266 均值 31.566%，ΔB/S -0.229 / -0.491 pp。
- **判定：** 建议收档。266 轮已接近平台，最近窗口对 S 仍低约 0.49 pp。
- **失败原因或未达标风险：** 跨图、跨位置的批统计会受场景组成和大量背景 token 影响，小批次下训练统计与验证的运行统计也可能偏离。第 96–105 轮曾领先 B 约 0.672 pp，但最近两个 10 轮窗口均值仅从约 31.554% 到 31.566%。BN 仿射权重初值为 1，不是 V16 的双零梯度阻断。
- **如何复核：** 同一权重评估原 `gamma` 与 `gamma=0`，同时比较 BN 的运行统计和按场景统计；若关掉明显恢复，再做配对训练。

### 运行-008

**AIFI-QKNorm** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-QKNorm/results.csv)

- **当前曲线（AP）：** e1 0.737% → e69 27.571% → e138 30.119% → e207 31.001% → e275 31.125%。峰值 e245 31.426%，AP50 峰值 e245 51.072%。
- **最近三个不重叠窗口：** e246–e255 均值 31.367%，ΔB/S -0.302 / -0.583 pp；e256–e265 均值 31.145%，ΔB/S -0.633 / -0.886 pp；e266–e275 均值 31.145%，ΔB/S -0.648 / -0.913 pp。
- **判定：** 建议收档。到 275 轮，继续原设置拉长的优先级很低。
- **失败原因或未达标风险：** 去掉向量模长以后，如果激活强度携带目标线索，排序可能被重排；全部键仍可见，早期较平的权重也可能让背景分摊增量。峰值在第 245 轮，最近三个对齐窗口差距从约 −0.58 扩至 −0.91 pp，未见长训反超。
- **如何复核：** 记录每头缩放、权重熵和含 GT 键的质量；按固定权重比较未归一化与部分保留模长。

### 运行-009

**AIFI-TGHBSA** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-TGHBSA/results.csv)

- **当前曲线（AP）：** e1 0.461% → e57 26.649% → e113 30.098% → e168 31.228% → e224 31.325%。峰值 e192 31.413%，AP50 峰值 e224 50.850%。
- **最近三个不重叠窗口：** e195–e204 均值 31.214%，ΔB/S -0.156 / -0.588 pp；e205–e214 均值 31.243%，ΔB/S -0.119 / -0.503 pp；e215–e224 均值 31.317%，ΔB/S -0.030 / -0.435 pp。
- **判定：** 建议暂停长训。到第 224 轮虽接近基础版，但对 S 的最近三个窗口仍均为负。
- **失败原因或未达标风险：** 高阶超边跨过原来的条带块，可能把相隔较远、纹理类似的背景与目标合为同组。门偏置为 −2，sigmoid 初始仍有约 0.12 的通路，不是严格恒等起点；224 轮近期改善尚未追平 S。
- **如何复核：** 固定权重关闭超图，按超边成员的空间距离和前景占比定位误混合，必要时限制半径再对照。

### 运行-010

**AIFI-PDSF** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-PDSF/results.csv)

- **当前曲线（AP）：** e1 0.577% → e66 27.582% → e131 30.353% → e195 31.008% → e260 31.204%。峰值 e237 31.376%，AP50 峰值 e237 50.614%。
- **最近三个不重叠窗口：** e231–e240 均值 31.276%，ΔB/S -0.265 / -0.781 pp；e241–e250 均值 31.105%，ΔB/S -0.470 / -0.851 pp；e251–e260 均值 31.176%，ΔB/S -0.534 / -0.760 pp。
- **判定：** 建议收档。260 轮对 S 缺口稳定在 0.76–0.85 pp，三窗几乎不动，不是收敛速度问题。
- **失败原因或未达标风险：** 极性分解假设在 VisDrone 的 P5 语义层没有兑现收益；PDSF 的注意力、门控与 FFN 一起替换了原生 AIFI，差距不能定位到单一成分。峰值后 20 余轮无改善。
- **如何复核：** 若复用该注意力，先在保留原生 AIFI FFN 的混搭版本上对照；记录极性分支输出的能量占比。

### 运行-011

**AIFI-BlockSparseV2** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV2/results.csv)

- **当前曲线（AP）：** e1 0.538% → e49 25.817% → e97 29.014% → e145 30.710% → e193 31.324%。峰值 e191 31.362%，AP50 峰值 e182 50.629%。
- **最近三个不重叠窗口：** e164–e173 均值 31.092%，ΔB/S +0.264 / -0.343 pp；e174–e183 均值 31.237%，ΔB/S +0.279 / -0.374 pp；e184–e193 均值 31.268%，ΔB/S +0.052 / -0.344 pp。
- **判定：** 建议暂停。到第 193 轮，近期仍只略好于基础版，和 BlockSparse 的差距未消失。
- **失败原因或未达标风险：** 每个头虽然同样选 top-4，但候选块从 100 个变成 25 个，每头可见的 P5 token 从 16–20 变成 64–80；多个头合起来还会覆盖更多区域。额外上下文可能稀释局部信息，且块形状、路由输入和头间共享同时改变，当前结果分不出三者的责任。
- **如何复核：** 先用相同 Q/K 路由比较 1×4 与 4×4，再在 1×4 下比较共享与逐头掩码；记录实际可见 token 数，而不是只对齐 top-k。

### 运行-012

**AIFI-Neighborhood** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-Neighborhood/results.csv)

- **当前曲线（AP）：** e1 0.347% → e62 26.816% → e123 29.983% → e183 31.095% → e244 31.165%。峰值 e241 31.343%，AP50 峰值 e241 50.559%。
- **最近三个不重叠窗口：** e215–e224 均值 30.964%，ΔB/S -0.383 / -0.789 pp；e225–e234 均值 31.212%，ΔB/S -0.213 / -0.737 pp；e235–e244 均值 31.253%，ΔB/S -0.293 / -0.803 pp。
- **判定：** 建议收档。244 轮仍同时落后 B 和 S。
- **失败原因或未达标风险：** 全局路径仍读取所有键，局部窗也包含不少邻域背景；两路相加不会恢复 BlockSparse 的块级排除。现有 P3/P4 路径已有局部信息，因此额外 P5 滑窗可能重复更新且缺少精细定位增益。
- **如何复核：** 同权重关掉邻域门，比较 7×7 与更小窗口的局部增量范数和小目标 AP；有实测收益再重跑。

### 运行-013

**AIFI-RABSA** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-RABSA/results.csv)

- **当前曲线（AP）：** e1 0.574% → e49 25.884% → e98 29.276% → e147 30.325% → e195 31.167%。峰值 e194 31.189%，AP50 峰值 e194 50.784%。
- **最近三个不重叠窗口：** e166–e175 均值 30.787%，ΔB/S -0.069 / -0.673 pp；e176–e185 均值 30.906%，ΔB/S -0.075 / -0.728 pp；e186–e195 均值 31.103%，ΔB/S -0.164 / -0.527 pp。
- **判定：** 建议暂停。已运行 195 轮，仍落后两基准。
- **失败原因或未达标风险：** **当前源码已证实 `gate_ls=0` 只关闭额外读出。** 寄存器列在主 softmax 中始终可见，仍会分走原有 token 的权重，因而不能把零门起点视作原版 S。竞争是否造成主要 AP 损失，现有 195 轮数据无法单独证明。
- **如何复核：** 冻结同一权重，分别屏蔽寄存器 K/V 和只关闭读出，观察权重分配与 AP；重跑时让主 softmax 的寄存器访问也可控。

### 运行-014

**AIFI-PDSF-BlockSparse** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-PDSF-BlockSparse/results.csv)

- **当前曲线（AP）：** e1 0.391% → e55 26.616% → e110 30.140% → e165 30.800% → e219 31.155%。峰值 e219 31.155%，AP50 峰值 e219 50.343%。
- **最近三个不重叠窗口：** e190–e199 均值 30.818%，ΔB/S -0.500 / -0.909 pp；e200–e209 均值 30.845%，ΔB/S -0.521 / -0.941 pp；e210–e219 均值 31.019%，ΔB/S -0.338 / -0.714 pp。
- **判定：** 建议停训。稀疏化把对 S 的缺口从约 −0.9 收到 −0.71 pp，但同轮仍比稠密版 PDSF 弱，且最佳轮停在末轮仍未见反超迹象。
- **失败原因或未达标风险：** 路由密度改变的同时，路由器输入（块均值+固定正弦编码）与 PDSF 原本的 K 侧编码并存，两套位置信息可能互相干扰；与原版 BlockSparse 的“位置编码进 V 与残差”也不同。219 轮无法分出路由可见集合与路由器输入的责任。
- **如何复核：** 固定 PDSF 结构只切换路由密度做同预算对照；记录每 query 实际可见 token 数并与原版 BlockSparse 对齐。

### 运行-015

**AIFI-MiTA** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-MiTA/results.csv)

- **当前曲线（AP）：** e1 0.305% → e56 26.747% → e111 29.725% → e166 30.610% → e221 31.046%。峰值 e187 31.112%，AP50 峰值 e196 50.477%。
- **最近三个不重叠窗口：** e192–e201 均值 31.047%，ΔB/S -0.288 / -0.726 pp；e202–e211 均值 30.868%，ΔB/S -0.510 / -0.891 pp；e212–e221 均值 30.976%，ΔB/S -0.380 / -0.762 pp。
- **判定：** 建议停训。第 187 轮达峰，到 221 轮仍低于两基准的近期水平。
- **失败原因或未达标风险：** P5 每个 query 最多读取 89 个候选，远多于 S 的 16–20 个，且候选由 landmark 间接决定，不保证含自身块。共享专家与路由专家在同一 softmax 里竞争，可能稀释目标邻域。
- **如何复核：** 冻结同一模型，分别屏蔽共享压缩键和缩小专家预算，并检查自身邻域覆盖、延迟和小目标召回。

### 运行-016

**AIFI-DFA** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DFA/results.csv)

- **当前曲线（AP）：** e1 0.515% → e48 25.398% → e95 28.859% → e142 30.233% → e189 30.907%。峰值 e189 30.907%，AP50 峰值 e179 50.314%。
- **最近三个不重叠窗口：** e160–e169 均值 30.357%，ΔB/S -0.496 / -1.115 pp；e170–e179 均值 30.633%，ΔB/S -0.272 / -0.895 pp；e180–e189 均值 30.844%，ΔB/S -0.264 / -0.773 pp。
- **判定：** 建议暂停当前长训。189 轮仍落后 B 和 S，先确认高频支路改善了哪些样本。
- **失败原因或未达标风险：** 高频路径会同时响应目标边缘与建筑、树冠等背景纹理；融合门若缺少对象级区分，强化高频并不等于强化目标。189 轮对 S 的差距有收窄，尚未追平，也没有频段与误检的归因数据。
- **如何复核：** 用同一检查点分别只开低频、高频和原融合，按类别和背景纹理切分误检；同时记录门分布。

### 运行-017

**AIFI_ForegroundGuided** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_ForegroundGuided/results.csv)

- **当前曲线（AP）：** e1 0.264% → e35 23.801% → e69 27.939% → e102 29.560% → e136 30.230%。峰值 e133 30.324%，AP50 峰值 e131 49.216%。
- **最近三个不重叠窗口：** e107–e116 均值 29.909%，ΔB/S +0.169 / -0.469 pp；e117–e126 均值 30.101%，ΔB/S +0.026 / -0.437 pp；e127–e136 均值 30.251%，ΔB/S +0.036 / -0.638 pp。
- **判定：** 建议暂停。先确认小目标得到足够的前景监督。
- **失败原因或未达标风险：** 前景标签以 P5 网格中心是否落入框来生成，小目标可能没有覆盖任何中心。学到的先验对所有 query 偏好同一批键，无法像 S 一样分 query 保留邻域；到 136 轮接近 B，但近 10 轮与 S 的差距较前一段扩大。
- **如何复核：** 统计 GT 框在 P5 上零正样本的比例；比较中心规则、软占比标签与关闭前景门，检查不同尺寸召回。

### 运行-018

**AIFI-P5RoutedP3V2** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P5RoutedP3V2/results.csv)

- **当前曲线（AP）：** e1 0.307% → e34 22.664% → e67 27.062% → e100 29.133% → e133 30.300%。峰值 e132 30.311%，AP50 峰值 e133 49.081%。
- **最近三个不重叠窗口：** e104–e113 均值 29.563%，ΔB/S -0.061 / -0.770 pp；e114–e123 均值 29.897%，ΔB/S -0.089 / -0.592 pp；e124–e133 均值 30.183%，ΔB/S +0.017 / -0.614 pp。
- **判定：** 暂缓延长。与 V1 的同预算对照不利：V1 在 e133 为 30.804%（best 30.860%），V2 落后约 0.50 pp、窗口均值差 0.517 pp；V1 才是当前值得复验的版本。
- **失败原因或未达标风险：** 相对 V1 同时改了 FFN 宽度、写回门和回传三项，133 轮的同预算落后无法分摊责任。前景条件门可能让写回过度依赖前景分数；对 S 缺口（−0.61 至 −0.71 pp）明显大于 V1 同期。
- **如何复核：** 对照“V1 只换 2048 FFN”与“V1 只加回传”两个单变量版本；记录前景门的实际取值分布与 V1 写回门的差异。

### 运行-019

**AIFI-BlockSparse-AIFI-TokenSwap** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse-AIFI-TokenSwap/results.csv)

- **当前曲线（AP）：** e1 0.401% → e39 23.808% → e77 27.740% → e115 29.237% → e153 30.077%。峰值 e149 30.230%，AP50 峰值 e149 49.276%。
- **最近三个不重叠窗口：** e124–e133 均值 29.646%，ΔB/S -0.520 / -1.151 pp；e134–e143 均值 29.851%，ΔB/S -0.591 / -1.179 pp；e144–e153 均值 30.117%，ΔB/S -0.536 / -1.264 pp。
- **判定：** 建议停训。自身涨分时对 S 的差距仍扩大，且同预算下落后 B。距目标还需 +1.959 pp，S 在相同阶段之后的峰值增量为 +0.687 pp。
- **失败原因或未达标风险：** 固定键数量仍会改变上下文：整块移除可能丢掉相邻目标的连贯证据；跨头平均权重高的零散 token 也未必对每个 query 有用。当前日志证实 AP 与召回率持续落后于 S，没有实际交换率、被移除键位置或逐目标覆盖诊断来确认具体原因。
- **如何复核：** 有权重时同一权重对比 `swap_fraction=0` 和原设置，记录实际交换比例、被换入/移出 token 的位置与目标覆盖、AP75/召回。若重做，用同训练配置的原版 S 配对，先验证替换规则，不续跑原设置。

### 运行-020

**AIFI-HNSA** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-HNSA/results.csv)

- **当前曲线（AP）：** e1 0.317% → e34 23.104% → e67 27.585% → e100 29.384% → e133 30.195%。峰值 e131 30.219%，AP50 峰值 e126 49.257%。
- **最近三个不重叠窗口：** e104–e113 均值 29.790%，ΔB/S +0.165 / -0.544 pp；e114–e123 均值 29.999%，ΔB/S +0.013 / -0.489 pp；e124–e133 均值 30.134%，ΔB/S -0.032 / -0.663 pp。
- **历史状态：** 保存至 e133，末窗略低于 B，低于 S。检查点记录 350 轮计划，现有产物未记录中止原因。

### 运行-021

**AIFI-BA** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BA/results.csv)

- **当前曲线（AP）：** e1 0.260% → e35 22.677% → e69 27.531% → e103 29.228% → e137 30.173%。峰值 e137 30.173%，AP50 峰值 e136 49.338%。
- **最近三个不重叠窗口：** e108–e117 均值 29.629%，ΔB/S -0.142 / -0.775 pp；e118–e127 均值 29.945%，ΔB/S -0.132 / -0.606 pp；e128–e137 均值 30.131%，ΔB/S -0.117 / -0.790 pp。
- **判定：** 建议暂停。137 轮近期已接近 B，但与 S 仍有明显差距。
- **失败原因或未达标风险：** **当前源码已证实采样梯度缺口。** 能量和温度只用来生成 `topk(...).indices`，后续直接 `gather` K/V，没有把采样分数接回损失；因此主检测损失不能通过选中索引训练能量/温度，Gumbel 扰动本身也不会使整数索引可微。每图共享的候选还不保证自身邻域。若历史训练使用这一实现，这能解释为什么‘可学习采样’未兑现，不能据此定量归因整段 AP 差距。
- **如何复核：** 先检查一次反传中 `energy_conv`、`temp_net` 梯度，再给采样器独立监督或可微权重；记录选中含 GT token 的比例。

### 运行-022

**AIFI-CoupledGraph** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-CoupledGraph/results.csv)

- **当前曲线（AP）：** e1 0.778% → e30 22.199% → e59 26.551% → e88 28.864% → e117 29.846%。峰值 e111 29.948%，AP50 峰值 e115 48.715%。
- **最近三个不重叠窗口：** e88–e97 均值 29.049%，ΔB/S +0.272 / -0.395 pp；e98–e107 均值 29.449%，ΔB/S +0.110 / -0.705 pp；e108–e117 均值 29.869%，ΔB/S +0.098 / -0.534 pp。
- **判定：** 短程待复核。近期连续领先 B，但对 S 缺口仍在 0.5 pp 以上且窗口间波动较大；可做有终点的消融后再决定延长。
- **失败原因或未达标风险：** 图展开作用在 64 维低秩变量上，P3 细节在限制算子下可能被压缩；P3、P5 两条流同时改，`fine_gain`/`coarse_gain` 初始 0.30/0.20 的独立轨迹没有日志，无法归因到单侧。
- **如何复核：** 分别只留 P5 支路、只留 P3 支路各跑一次；记录两路增益门的训练轨迹与步数 2/4 对照。

### 运行-023

**AIFI_RetrievalAugmented** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI_RetrievalAugmented/results.csv)

- **当前曲线（AP）：** e1 0.332% → e29 21.891% → e58 26.584% → e87 28.776% → e115 29.674%。峰值 e110 29.787%，AP50 峰值 e110 48.531%。
- **最近三个不重叠窗口：** e86–e95 均值 28.947%，ΔB/S +0.255 / -0.380 pp；e96–e105 均值 29.313%，ΔB/S +0.106 / -0.726 pp；e106–e115 均值 29.681%，ΔB/S -0.018 / -0.676 pp。
- **判定：** 建议暂停。保留队列诊断价值，暂不增加训练轮次。
- **失败原因或未达标风险：** 历史 token 来自其它场景和较旧权重，内容相似不保证是同类目标。队列在验证期固定，也可能使训练与验证的检索来源不同；115 轮近期接近 B，未达到 S。
- **如何复核：** 冻结权重对比原队列、清空/关检索、由当前权重重建的训练队列，记录检索年龄与误检。

### 运行-024

**AIFI-SigAttn** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-SigAttn/results.csv)

- **当前曲线（AP）：** e1 0.294% → e29 21.691% → e57 26.593% → e85 28.543% → e113 29.535%。峰值 e111 29.615%，AP50 峰值 e111 48.210%。
- **最近三个不重叠窗口：** e84–e93 均值 28.756%，ΔB/S +0.119 / -0.474 pp；e94–e103 均值 29.112%，ΔB/S +0.027 / -0.773 pp；e104–e113 均值 29.523%，ΔB/S -0.102 / -0.811 pp。
- **判定：** 建议停训。113 轮的最近窗口和差距走势不支持继续投入。
- **失败原因或未达标风险：** 行内权重和会随图像和查询变化，不像 softmax 固定为 1；背景 token 可同时贡献较大的总响应，后续归一化也不能还原权重分配。第 37–46 轮曾领先 B 约 0.360 pp，但对 S 最近三段差距为 −0.474、−0.773、−0.811 pp。该轨迹支持停训，未隔离激活函数与位置注入。
- **如何复核：** 固定位置编码路径，分别比较 softmax、原 sigmoid 和归一化 sigmoid；记录权重行和、前景质量与输出范数。

### 运行-025

**AIFI-BlockSparseQHGate** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseQHGate/results.csv)

- **当前曲线（AP）：** e1 0.310% → e29 21.613% → e57 26.675% → e84 28.267% → e112 29.582%。峰值 e112 29.582%，AP50 峰值 e110 48.224%。
- **最近三个不重叠窗口：** e83–e92 均值 28.532%，ΔB/S -0.073 / -0.654 pp；e93–e102 均值 29.142%，ΔB/S +0.111 / -0.659 pp；e103–e112 均值 29.471%，ΔB/S -0.105 / -0.850 pp。
- **判定：** 建议暂停。最近三段对 S 没有收敛迹象。
- **失败原因或未达标风险：** 门可按查询重配头响应，但不会修正错选的键；也可能优先放大对分类容易的头，降低弱小目标依赖的头的贡献。约百轮的曲线比 S 持续落后，尚无每头的贡献证据。
- **如何复核：** 同一权重将门重置为 1，观察按头门分布、AP 与小目标误检；区别门造成的验证变化和训练时共适应。

### 运行-026

**AIFI-AgentAttention** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-AgentAttention/results.csv)

- **当前曲线（AP）：** e1 0.671% → e29 20.979% → e56 25.601% → e83 27.689% → e111 29.201%。峰值 e111 29.201%，AP50 峰值 e111 48.401%。
- **最近三个不重叠窗口：** e82–e91 均值 27.983%，ΔB/S -0.571 / -1.153 pp；e92–e101 均值 28.445%，ΔB/S -0.539 / -1.276 pp；e102–e111 均值 29.019%，ΔB/S -0.501 / -1.281 pp。
- **判定：** 建议停训。当前 49-agent 方案有超过百轮的稳定劣势。
- **失败原因或未达标风险：** agent 是信息汇聚瓶颈，小目标信号可能在汇总进共享 K/V 时被覆盖；位置编码进 V 又同时改变内容通路。第 111 轮最近三个窗口对 S 均落后超过 1 个百分点；V2 同时改了三项，无法单靠版本差异分摊责任。
- **如何复核：** 分别只增 agent 数、只去掉 V 上的位置编码、只加局部补充；记录按目标尺寸的候选召回及 agent 空间覆盖。

### 运行-027

**AIFI-BlockSparseV8** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV8/results.csv)

- **当前曲线（AP）：** e1 0.307% → e25 19.609% → e49 24.923% → e74 27.453% → e98 29.064%。峰值 e98 29.064%，AP50 峰值 e98 47.573%。
- **最近三个不重叠窗口：** e69–e78 均值 27.417%，ΔB/S -0.385 / -0.966 pp；e79–e88 均值 28.324%，ΔB/S -0.082 / -0.645 pp；e89–e98 均值 28.879%，ΔB/S +0.055 / -0.632 pp。
- **判定：** 暂不续训。第 98 轮已接近基础版，但离 BlockSparse 的最近窗口仍有明显差距。
- **失败原因或未达标风险：** 教师是同一个训练中的模型在无掩码时给出的注意力，不提供额外目标标签；稠密权重中的高响应区域也可能是背景。KL 可改变共享输入特征，因而有机会把 BlockSparse 原先避开的关系拉回路由。这里没有教师前景覆盖率或 KL 消融证据。
- **如何复核：** 固定前向结构只开关 KL，分别统计教师/路由选择含 GT 的块比例；若监督有用，再按阶段调低权重。

### 运行-028

**AIFI-SET** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-SET/results.csv)

- **当前曲线（AP）：** e1 0.527% → e29 21.581% → e57 25.509% → e85 27.626% → e113 29.029%。峰值 e113 29.029%，AP50 峰值 e113 48.096%。
- **最近三个不重叠窗口：** e84–e93 均值 27.781%，ΔB/S -0.856 / -1.449 pp；e94–e103 均值 28.326%，ΔB/S -0.759 / -1.559 pp；e104–e113 均值 28.768%，ΔB/S -0.857 / -1.566 pp。
- **判定：** 建议停训。最近三段与 S 差距约为 1.45–1.57 pp。
- **失败原因或未达标风险：** 全图频率无法直接区分目标边缘与相同频带的背景纹理。若频域门改变了小目标的 Q/K 相似度，保留原 V 也无法让目标重新进入高权重邻域；113 轮仍明显落后。
- **如何复核：** 保留 V 与位置路径，关闭频谱修正后同权重评估；按频带和背景类型记录错误及谱门分布。

### 运行-029

**AIFI-BlockSparse-Pola** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse-Pola/results.csv)

- **当前曲线（AP）：** e1 0.375% → e28 20.821% → e55 25.529% → e83 27.737% → e110 28.933%。峰值 e110 28.933%，AP50 峰值 e110 48.132%。
- **最近三个不重叠窗口：** e81–e90 均值 27.813%，ΔB/S -0.687 / -1.271 pp；e91–e100 均值 28.204%，ΔB/S -0.725 / -1.436 pp；e101–e110 均值 28.734%，ΔB/S -0.743 / -1.544 pp。
- **判定：** 建议停训。修正项本应只在等价的支撑集内改排序，结果稳定落后于原版 BlockSparse 且三个窗口差距逐段扩大。
- **失败原因或未达标风险：** 设计假设是“同/反号键的质量抵消被点积和 softmax 抹掉”。修正只改 logits、不改可见集合，若抵消原本无害，该项只会引入噪声；110 轮没有记录 `polarity_gain` 的取值，无法区分修正量不足、方向错误或假设不成立。
- **如何复核：** 固定权重记录逐头 `polarity_gain` 轨迹与修正前后 top-k 块选择的翻转率；与同预算原版 BlockSparse 配对复跑。

### 运行-030

**AIFI-BlockSparse-SLGM** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse-SLGM/results.csv)

- **当前曲线（AP）：** e1 0.292% → e25 20.064% → e50 24.737% → e75 27.074% → e99 28.581%。峰值 e99 28.581%，AP50 峰值 e99 47.380%。
- **最近三个不重叠窗口：** e70–e79 均值 27.067%，ΔB/S -0.795 / -1.379 pp；e80–e89 均值 27.707%，ΔB/S -0.751 / -1.324 pp；e90–e99 均值 28.292%，ΔB/S -0.582 / -1.278 pp。
- **判定：** 建议停训。第 99 轮虽然刷新自身峰值，最近对 S 的差距只小幅收窄，仍约 1.28 pp。
- **失败原因或未达标风险：** 对齐基础版，最近窗口 mAP50 仍高约 0.090 pp，但 mAP50–95 低 0.582 pp，说明单看 0.50 会掩盖差距；没有独立 AP75 不能断定具体是高 IoU 定位。邻域距离统计可能在跨背景/前景边界时压低对定位有用的键，这仍是推断。最近 20 轮对 S 平均约 −1.301 pp。
- **如何复核：** 冻结同一权重将距离强度设为 0，对比 AP50、AP75、AP75 以上分阈值结果；若信号只在部分尺度有用，再重新训练消融。

### 运行-031

**AIFI-BlockSparseV5** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV5/results.csv)

- **当前曲线（AP）：** e1 0.506% → e21 19.460% → e41 24.279% → e60 26.206% → e80 27.886%。峰值 e79 27.944%，AP50 峰值 e79 45.798%。
- **最近三个不重叠窗口：** e51–e60 均值 25.679%，ΔB/S -0.479 / -0.996 pp；e61–e70 均值 26.743%，ΔB/S -0.454 / -0.976 pp；e71–e80 均值 27.715%，ΔB/S -0.205 / -0.793 pp。
- **判定：** 建议暂缓续训。当前阶段仍落后 S，验证原因比单纯延长更有价值。
- **失败原因或未达标风险：** 把块向量的模长从路由里去掉后，两个方向相似但激活强度差很大的块更难区分。若高响应块与目标邻域相关，单用方向会漏掉原版能访问的候选块；80 轮的数据支持当前路由未带来收益，未证明模长总有价值。
- **如何复核：** 固定一批 P5 特征重放原始点积与余弦选块，对比含 GT 块命中率，另设一路显式保留模长的路由做同预算消融。

### 运行-032

**AIFI_FoundationDistill** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_FoundationDistill/results.csv)

- **当前曲线（AP）：** e1 0.717% → e16 17.593% → e31 22.450% → e46 25.500% → e61 26.852%。峰值 e61 26.852%，AP50 峰值 e61 43.935%。
- **最近三个不重叠窗口：** e32–e41 均值 23.729%，ΔB/S +0.418 / -0.326 pp；e42–e51 均值 25.410%，ΔB/S +0.479 / -0.243 pp；e52–e61 均值 26.447%，ΔB/S +0.177 / -0.327 pp。
- **判定：** 记录待核实。先确认蒸馏真实生效，不把早期落后归因给教师。
- **失败原因或未达标风险：** 配置未传教师目录，当前源码可从 `SD_FEATURE_ROOT` 获取；没有目录或单张样本缺少缓存时，辅助损失可以不产生。这是已核对的生效条件，历史日志没有命中率或蒸馏项，不能确认 61 轮结果测试过有效蒸馏。若缓存使用原图，增强后的学生图还须验证坐标对齐。
- **如何复核：** 先确认缓存命中、增强对齐、辅助损失非零和对齐头在优化器内，再做同种子开启/关闭蒸馏的比较。

### 运行-033

**AIFI-BlockSparseV3** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV3/results.csv)

- **当前曲线（AP）：** e1 0.287% → e16 17.367% → e31 21.911% → e46 24.903% → e61 26.669%。峰值 e61 26.669%，AP50 峰值 e61 43.929%。
- **最近三个不重叠窗口：** e32–e41 均值 23.146%，ΔB/S -0.165 / -0.909 pp；e42–e51 均值 24.954%，ΔB/S +0.023 / -0.700 pp；e52–e61 均值 26.230%，ΔB/S -0.040 / -0.543 pp。
- **判定：** 有阶段性信号。尚未追平 S，完成同轮消融后再考虑延长。
- **失败原因或未达标风险：** 稀疏主输出乘 `1+gate_sparse`，局部输出才由零门关闭；起点仍不是原版 BlockSparse，因为掩码、分块和 V 路径都已经改变。61 轮仍落后，当前无法分开归一化导致的选块差异、空间块的覆盖变化和局部支路的贡献。
- **如何复核：** 先检查两条门和分支梯度的前 20 轮曲线；在固定原版掩码下只加入 DWConv，避免同时改 Q/K、V 和路由。

### 运行-034

**AIFI-BlockSparseV14** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV14/results.csv)

- **当前曲线（AP）：** e1 0.538% → e15 17.284% → e29 21.804% → e44 24.812% → e58 26.314%。峰值 e58 26.314%，AP50 峰值 e58 43.085%。
- **最近三个不重叠窗口：** e29–e38 均值 22.951%，ΔB/S +0.167 / -0.463 pp；e39–e48 均值 24.781%，ΔB/S +0.347 / -0.465 pp；e49–e58 均值 25.866%，ΔB/S -0.043 / -0.587 pp。
- **判定：** 有阶段性信号。尚未追平 S，完成同轮消融后再考虑延长。
- **失败原因或未达标风险：** 回到 dense masked 路径后仍落后 S，自适应规则本身至少没有在这条 58 轮轨迹上带来可见收益。它改变了每块可见上下文大小；V12 更短且历史设置未完整留存，不能据此判定 gather 与 dense 的精度高低。
- **如何复核：** 在同一权重和输入上先比对 V12/V14 的选块及前向结果，再固定 V14 的算子，对照 CDF 与固定 top-4。

### 运行-035

**AIFI-DualAxisEntmax** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DualAxisEntmax/results.csv)

- **当前曲线（AP）：** e1 0.597% → e16 17.249% → e31 21.423% → e47 24.271% → e62 26.059%。峰值 e62 26.059%，AP50 峰值 e62 43.856%。
- **最近三个不重叠窗口：** e33–e42 均值 22.759%，ΔB/S -0.724 / -1.492 pp；e43–e52 均值 24.335%，ΔB/S -0.753 / -1.450 pp；e53–e62 均值 25.577%，ΔB/S -0.804 / -1.300 pp。
- **判定：** 建议停训。62 轮内对 B 稳定落后约 0.8 pp，三窗走势几乎不动。
- **失败原因或未达标风险：** entmax 的零支持会完全切断部分键；P5 每行/列只有 20 个 token，双轴竞争可能过度稀疏化远距离小目标对。差距不随训练收窄，与“只是起步慢”不符。
- **如何复核：** 单一切换 entmax→softmax 记录零支持 token 比例与注意力熵；若零支持集中在背景，可试只在列轴竞争。

### 运行-036

**AIFI-DiffAttn** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DiffAttn/results.csv)

- **当前曲线（AP）：** e1 0.230% → e16 16.949% → e31 21.323% → e45 24.180% → e60 25.867%。峰值 e60 25.867%，AP50 峰值 e60 43.485%。
- **最近三个不重叠窗口：** e31–e40 均值 22.317%，ΔB/S -0.828 / -1.540 pp；e41–e50 均值 24.188%，ΔB/S -0.575 / -1.325 pp；e51–e60 均值 25.313%，ΔB/S -0.845 / -1.362 pp。
- **判定：** 建议暂缓续训。当前阶段仍落后 S，验证原因比单纯延长更有价值。
- **失败原因或未达标风险：** 相减会改变聚合的符号和总尺度。两路在真小目标上若也有共同响应，减掉的就不只是背景；60 轮未显示该抑制机制能追平 S。
- **如何复核：** 记录每个头的系数，固定权重分别用 `lambda=0` 与原系数验证，比较目标与背景 token 的相减前后响应。

### 运行-037

**AIFI_RetrievalBlockSparse** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI_RetrievalBlockSparse/results.csv)

- **当前曲线（AP）：** e1 0.596% → e15 16.942% → e29 21.236% → e42 23.790% → e56 25.698%。峰值 e56 25.698%，AP50 峰值 e56 43.202%。
- **最近三个不重叠窗口：** e27–e36 均值 21.818%，ΔB/S -0.529 / -1.105 pp；e37–e46 均值 23.641%，ΔB/S -0.469 / -1.303 pp；e47–e56 均值 25.109%，ΔB/S -0.551 / -1.121 pp。
- **判定：** 建议暂缓续训。当前阶段仍落后 S，验证原因比单纯延长更有价值。
- **失败原因或未达标风险：** 即便不改变图内掩码，检索仍会从图外引入局部几何无关的值；重复场景中的背景可能成为高相似键。56 轮近期虽比前段稍接近 S，尚没有证据表明记忆分支提高了有效上下文。
- **如何复核：** 对齐原版 S，用同一检查点关门和重建队列，比较拥挤场景定位误差与检索键来源；和稠密检索版分开分析。

### 运行-038

**AIFI-BlockSparseV6** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV6/results.csv)

- **当前曲线（AP）：** e1 0.311% → e15 17.918% → e28 21.728% → e41 23.578% → e55 25.281%。峰值 e55 25.281%，AP50 峰值 e55 41.883%。
- **最近三个不重叠窗口：** e26–e35 均值 22.169%，ΔB/S +0.082 / -0.484 pp；e36–e45 均值 23.475%，ΔB/S -0.487 / -1.304 pp；e46–e55 均值 24.737%，ΔB/S -0.792 / -1.386 pp。
- **判定：** 建议暂缓续训。当前阶段仍落后 S，验证原因比单纯延长更有价值。
- **失败原因或未达标风险：** 四个 token 估出来的标准差很容易响应屋顶纹理、路沿或光照边界；标准差参与点积时，背景块也可能因都高方差而被判相似。55 轮明显落后，现有记录没有选块到 GT 的分布可验证这一解释。
- **如何复核：** 分别记录均值项、标准差项对路由分数的贡献，比较标准差权重 0、较小值与当前值的前景选块率。

### 运行-039

**AIFI-DTSBS** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-DTSBS/results.csv)

- **当前曲线（AP）：** e1 0.716% → e14 16.307% → e27 20.537% → e41 23.363% → e54 25.236%。峰值 e54 25.236%，AP50 峰值 e54 42.560%。
- **最近三个不重叠窗口：** e25–e34 均值 21.128%，ΔB/S -0.691 / -1.243 pp；e35–e44 均值 23.105%，ΔB/S -0.706 / -1.505 pp；e45–e54 均值 24.584%，ΔB/S -0.800 / -1.434 pp。
- **判定：** 建议暂缓续训。当前阶段仍落后 S，验证原因比单纯延长更有价值。
- **失败原因或未达标风险：** 值侧重权后没有重新归一化，参与度既改信息选择又改变每个 query 的输出总尺度。强背景或容易分类的 token 若被放大，原块内弱目标会进一步被压低。54 轮无精度证据支持这一门控。
- **如何复核：** 比较恒等增益、原值门及按有效权重重归一化的值门，同时监测行内质量和前景/背景增益分布。

### 运行-040

**AIFI-CPAFFN** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-CPAFFN/results.csv)

- **当前曲线（AP）：** e1 0.186% → e13 16.231% → e25 20.250% → e38 23.709% → e50 25.228%。峰值 e50 25.228%，AP50 峰值 e50 41.881%。
- **最近三个不重叠窗口：** e21–e30 均值 20.423%，ΔB/S -0.273 / -0.752 pp；e31–e40 均值 23.190%，ΔB/S +0.045 / -0.667 pp；e41–e50 均值 24.695%，ΔB/S -0.068 / -0.818 pp。
- **判定：** 建议暂缓续训。当前阶段仍落后 S，验证原因比单纯延长更有价值。
- **失败原因或未达标风险：** 它调整的是通道内响应曲线，不会提高 query 访问正确目标块的概率；若主要误差来自交互覆盖，改变激活可能只重新缩放原有响应。50 轮未见修正能弥补 S 的差距。
- **如何复核：** 冻结训练权重关闭分段修正，按通道查看有效斜率及被放大样本是否主要来自背景；保持注意力不动。

### 运行-041

**AIFI-MuViT** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-MuViT/results.csv)

- **当前曲线（AP）：** e1 0.237% → e12 16.149% → e23 19.862% → e35 23.009% → e46 24.861%。峰值 e46 24.861%，AP50 峰值 e46 41.246%。
- **最近三个不重叠窗口：** e17–e26 均值 19.394%，ΔB/S +0.032 / -0.430 pp；e27–e36 均值 22.171%，ΔB/S -0.175 / -0.752 pp；e37–e46 均值 24.093%，ΔB/S -0.017 / -0.852 pp。
- **判定：** 建议暂缓续训。当前阶段仍落后 S，验证原因比单纯延长更有价值。
- **失败原因或未达标风险：** 不同尺度的 token 数相差很大；共用一次 softmax 时，较高分辨率的键集合可能占走更多权重。P3/P4 已由 FSV7 参与融合，重复注入未必改善定位；46 轮缺少分尺度注意力份额验证。
- **如何复核：** 冻结权重比较只读 P5、P5+P4、三个尺度，按尺度汇总注意力质量及小目标召回；保留足量训练对照。

### 运行-042

**AIFI-BlockSparseV16** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV16/results.csv)

- **当前曲线（AP）：** e1 0.844% → e11 16.318% → e21 19.542% → e32 22.773% → e42 24.593%。峰值 e42 24.593%，AP50 峰值 e42 41.118%。
- **最近三个不重叠窗口：** e13–e22 均值 18.362%，ΔB/S +0.512 / -0.042 pp；e23–e32 均值 21.522%，ΔB/S +0.244 / -0.271 pp；e33–e42 均值 23.763%，ΔB/S +0.281 / -0.488 pp。
- **判定：** 建议停用这个实现。这里确认的是新增支路学不起来，主检测器的 AP 仍正常上升。
- **失败原因或未达标风险：** **当前源码已证实初始化缺陷。** 局部末端 BN 的权重和偏置均为 0，局部输出为 0；同时 `gamma=0`。于是 `dL/dgamma=0`，进入局部支路的梯度也被 `gamma` 截断。在按此源码从头初始化且无外部权重改变两端的条件下，局部分支无法启动。没有历史检查点的门值，不能把这条曲线与 S 的全部差距归因给死支路。
- **如何复核：** 保留并联顺序，先只取消其中一处零初始化，并检查首个反传的 `gamma.grad`、末端 BN 梯度和局部输出；不要续训同一死门版本。

### 运行-043

**AIFI-ASConvFFN** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-ASConvFFN/results.csv)

- **当前曲线（AP）：** e1 0.257% → e13 15.687% → e24 19.606% → e35 22.387% → e47 24.432%。峰值 e47 24.432%，AP50 峰值 e47 41.223%。
- **最近三个不重叠窗口：** e18–e27 均值 19.004%，ΔB/S -0.711 / -1.152 pp；e28–e37 均值 21.844%，ΔB/S -0.742 / -1.333 pp；e38–e47 均值 23.831%，ΔB/S -0.435 / -1.273 pp。
- **判定：** 建议暂缓续训。当前阶段仍落后 S，验证原因比单纯延长更有价值。
- **失败原因或未达标风险：** 固定条带卷积提供垂直和水平相邻信息，但会跨过真实实例边界；拥挤图像中相邻 token 可能来自不同目标。47 轮落后表明当前补充没有转化为收益，不能分清垂直补充与额外水平混合各自的影响。
- **如何复核：** 分别冻结水平/垂直门为零，检查哪一方向与拥挤场景的重复检出或定位误差相关。

### 运行-044

**AIFI-BinaryAttention** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BinaryAttention/results.csv)

- **当前曲线（AP）：** e1 0.706% → e14 16.299% → e27 20.532% → e39 22.799% → e52 24.189%。峰值 e52 24.189%，AP50 峰值 e52 40.409%。
- **最近三个不重叠窗口：** e23–e32 均值 20.538%，ΔB/S -0.740 / -1.255 pp；e33–e42 均值 22.495%，ΔB/S -0.988 / -1.756 pp；e43–e52 均值 23.730%，ΔB/S -1.358 / -2.055 pp。
- **判定：** 建议暂停。52 轮已落后 B 和 S，近期差距还在拉开。
- **失败原因或未达标风险：** 一位符号丢掉了 Q/K 的响应幅度和同符号内的差异，近似得分更易碰撞，弱小目标与纹理背景难分。52 轮最近三个窗口对 S 的差距连续扩大，保留高精度 V 也无法恢复已在匹配阶段丢掉的排序信息。
- **如何复核：** 冻结一批输入，比较浮点、1-bit 和 2-bit 的邻居排名一致率和 AP；若没有实测算力收益，维持归档。

### 运行-045

**AIFI-ASB** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-ASB/results.csv)

- **当前曲线（AP）：** e1 0.609% → e10 15.558% → e19 19.062% → e28 21.891% → e37 23.958%。峰值 e37 23.958%，AP50 峰值 e37 40.014%。
- **最近三个不重叠窗口：** e8–e17 均值 16.488%，ΔB/S +0.718 / +0.076 pp；e18–e27 均值 20.256%，ΔB/S +0.541 / +0.100 pp；e28–e37 均值 23.042%，ΔB/S +0.456 / -0.135 pp。
- **判定：** 短程候选。37 轮近期接近 S，但早期领先没有延续；只安排有终点的消融。
- **失败原因或未达标风险：** 锚的顺序由空间网格展开，跨行相邻的序列位置不一定在图上相邻；池化摘要也会弱化单 token 目标。此前两个十轮窗口略好于 S，最近窗口 −0.135 pp，早期起伏还不足以支持或否定锚机制。
- **如何复核：** 记录回写门与锚响应；同一预算比较关闭扫描、固定顺序和交替行列扫描。

### 运行-046

**AIFI_RegisterBlockSparse** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI_RegisterBlockSparse/results.csv)

- **当前曲线（AP）：** e1 0.248% → e11 15.822% → e21 19.314% → e31 22.251% → e41 23.916%。峰值 e41 23.916%，AP50 峰值 e41 39.873%。
- **最近三个不重叠窗口：** e12–e21 均值 17.797%，ΔB/S +0.334 / -0.243 pp；e22–e31 均值 21.079%，ΔB/S +0.087 / -0.411 pp；e32–e41 均值 23.226%，ΔB/S -0.086 / -0.830 pp。
- **判定：** 暂缓续训。早期落后明显，先验证结构假设；现有轮数不足以判断最终上限。
- **失败原因或未达标风险：** **当前前向可确认**：图像与寄存器同次更新，图像读取的是更新前的寄存器 K/V；更新后的 `reg_out` 仅用于辅助监督，不在这一层回注图像。所以这层并未直接实现同图上下文的‘先写后读’，共享寄存器列却占用了 softmax 质量。41 轮不能量化两者的影响。
- **如何复核：** 在同权重先屏蔽寄存器列验证其直接影响，再对照真正顺序读写的两阶段实现，固定图级监督。

### 运行-047

**AIFI-BlockSparseV9** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV9/results.csv)

- **当前曲线（AP）：** e1 0.993% → e12 15.978% → e23 19.351% → e33 22.063% → e44 23.810%。峰值 e44 23.810%，AP50 峰值 e44 40.661%。
- **最近三个不重叠窗口：** e15–e24 均值 18.400%，ΔB/S -0.225 / -0.732 pp；e25–e34 均值 21.071%，ΔB/S -0.747 / -1.299 pp；e35–e44 均值 23.163%，ΔB/S -0.648 / -1.447 pp。
- **判定：** 暂缓续训。早期落后明显，先验证结构假设；现有轮数不足以判断最终上限。
- **失败原因或未达标风险：** V6 会改变哪些块被硬选中，压缩支路则重新纳入未选块的平均特征。两路不能保证互补：高纹理背景可能同时影响选择与压缩输出。44 轮未见两者叠加收益，单跑这次不能判断交互项的符号。
- **如何复核：** 同起点跑 2×2 对照（标准差有/无、压缩支路有/无），分别记录选块覆盖和压缩门值。

### 运行-048

**AIFI-mHCPFBSA** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-mHCPFBSA/results.csv)

- **当前曲线（AP）：** e1 0.207% → e10 15.341% → e19 18.583% → e29 21.618% → e38 23.644%。峰值 e38 23.644%，AP50 峰值 e38 39.514%。
- **最近三个不重叠窗口：** e9–e18 均值 16.661%，ΔB/S +0.418 / -0.199 pp；e19–e28 均值 19.983%，ΔB/S -0.073 / -0.520 pp；e29–e38 均值 22.700%，ΔB/S -0.085 / -0.715 pp。
- **判定：** 建议暂停。早期（e9–e18）对 S 只差 0.2 pp，之后逐窗扩大到 −0.71 pp；四机制叠加无法归因，先做成分消融再谈训练。
- **失败原因或未达标风险：** 渐进稀疏的阶段切换、Sinkhorn 流混合与统计 FFN 门都在训练中后期改变梯度行为，差距扩大恰好出现在这些调度生效之后。38 轮没有混合矩阵熵、top-k 命中或门取值的日志，属待证实假设。
- **如何复核：** 每次只保留一个机制（mHC-only、PFA-only、RoPE-only、统计 FFN-only）各开短程；记录 Sinkhorn 矩阵熵与各阶段 top-k 命中率。

### 运行-049

**AIFI-DGMB** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-DGMB/results.csv)

- **当前曲线（AP）：** e1 0.195% → e10 14.998% → e19 18.673% → e27 21.504% → e36 23.579%。峰值 e36 23.579%，AP50 峰值 e36 39.138%。
- **最近三个不重叠窗口：** e7–e16 均值 15.546%，ΔB/S +0.250 / -0.390 pp；e17–e26 均值 19.594%，ΔB/S +0.232 / -0.229 pp；e27–e36 均值 22.603%，ΔB/S +0.257 / -0.319 pp。
- **判定：** 短程待复核。近阶段差距较小，可做有终点的配对实验；暂无长期反超证据。
- **失败原因或未达标风险：** 不同目标的块摘要进入同一状态，后读到的块可能覆盖早先的信息；块均值对弱小目标不够敏感。36 轮领先 B，但对 S 的最近两段没有连续收窄，无法证明哪条门贡献有效。
- **如何复核：** 分别关读门与输出门，检查状态更新的范数和顺序翻转的影响；不要把两个独立门等同于串联双零死门。

### 运行-050

**AIFI-DWSA** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DWSA/results.csv)

- **当前曲线（AP）：** e1 0.532% → e10 15.294% → e19 18.616% → e28 21.227% → e37 23.556%。峰值 e37 23.556%，AP50 峰值 e37 39.014%。
- **最近三个不重叠窗口：** e8–e17 均值 16.268%，ΔB/S +0.497 / -0.144 pp；e18–e27 均值 19.659%，ΔB/S -0.056 / -0.497 pp；e28–e37 均值 22.588%，ΔB/S +0.002 / -0.589 pp。
- **判定：** 暂不延长。与 B 同期持平，但对 S 的差距逐窗从 −0.14 扩到 −0.59 pp，当前轨迹没有追平迹象。
- **失败原因或未达标风险：** NLformer 的窗口去噪设计面向图像去噪；5×5 窗口在 20×20 的 P5 网格上远小于原全局注意力感受野，二阶通道项与秩-2 修正又同时引入。37 轮的差距扩大可能是设计性损失而非收敛问题。
- **如何复核：** 若续做，先对照窗口 5→9 与去掉秩-2 修正的单变量版本；记录每头实际参与键的空间分布。

### 运行-051

**AIFI-BlockSparseV17** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV17/results.csv)

- **当前曲线（AP）：** e1 0.492% → e11 15.289% → e21 18.799% → e30 21.284% → e40 23.492%。峰值 e40 23.492%，AP50 峰值 e40 39.819%。
- **最近三个不重叠窗口：** e11–e20 均值 16.797%，ΔB/S -0.273 / -0.868 pp；e21–e30 均值 20.053%，ΔB/S -0.642 / -1.121 pp；e31–e40 均值 22.480%，ΔB/S -0.664 / -1.377 pp。
- **判定：** 暂缓续训。早期落后明显，先验证结构假设；现有轮数不足以判断最终上限。
- **失败原因或未达标风险：** 去掉外门解决了双零阻断，但还把并联改为串联，局部输出可以直接改变后续的选块描述子。40 轮落后不代表‘解锁梯度’有害；窗口更新是否引起不稳定选块或改变窗口边界邻域，仍须测。
- **如何复核：** 对照 V16 的修复并联版与 V17 串联版，只变融合顺序，检查路由切换率与局部梯度。

### 运行-052

**AFFI-TWCBS** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AFFI-TWCBS/results.csv)

- **当前曲线（AP）：** e1 0.343% → e10 15.659% → e19 18.824% → e27 21.318% → e36 23.404%。峰值 e36 23.404%，AP50 峰值 e36 38.880%。
- **最近三个不重叠窗口：** e7–e16 均值 16.020%，ΔB/S +0.725 / +0.084 pp；e17–e26 均值 19.643%，ΔB/S +0.282 / -0.180 pp；e27–e36 均值 22.390%，ΔB/S +0.044 / -0.532 pp。
- **判定：** 短程待观察。近期落后 S，优先完成下述消融，再决定是否延长。
- **失败原因或未达标风险：** 第二程根据已混合的特征重新选块，若重新访问相似上下文，可能重复平均响应而没有形成有用校正。第 7–16 轮平均略高于 S，后两段转负；日志目录和配置拼写不同，结构归因须以历史训练命令确认。
- **如何复核：** 先确认运行的 YAML；然后固定权重只关闭第二程，检查两程选块重叠和校正项相对第一程的范数。

### 运行-053

**AIFI-LeaveOneOutRidge** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-LeaveOneOutRidge/results.csv)

- **当前曲线（AP）：** e1 1.019% → e9 14.312% → e17 17.690% → e24 20.348% → e32 22.474%。峰值 e32 22.474%，AP50 峰值 e32 37.372%。
- **最近三个不重叠窗口：** e3–e12 均值 12.118%，ΔB/S -0.211 / -0.960 pp；e13–e22 均值 17.861%，ΔB/S +0.012 / -0.542 pp；e23–e32 均值 21.343%，ΔB/S +0.065 / -0.451 pp。
- **判定：** 短程待观察。与 B 同期持平，对 S 的缺口从 −0.96 收到 −0.45 pp；趋势有限但方向正确，可用少量轮次复核后再决定。
- **失败原因或未达标风险：** 留一回归是线性混合，表达力低于注意力，能追平 S 需要键值投影承担非线性。32 轮没有逐头 ridge 取值日志，收窄趋势也可能是噪声。
- **如何复核：** 记录各头 ridge 的训练轨迹；与同参数量的一层标准注意力在同预算下对照。

### 运行-054

**AIFI-CoPPEBS** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-CoPPEBS/results.csv)

- **当前曲线（AP）：** e1 0.342% → e10 14.790% → e19 18.101% → e27 20.333% → e36 22.355%。峰值 e36 22.355%，AP50 峰值 e36 38.186%。
- **最近三个不重叠窗口：** e7–e16 均值 15.202%，ΔB/S -0.093 / -0.734 pp；e17–e26 均值 18.839%，ΔB/S -0.523 / -0.984 pp；e27–e36 均值 21.343%，ΔB/S -1.003 / -1.579 pp。
- **判定：** 暂缓续训。早期落后明显，先验证结构假设；现有轮数不足以判断最终上限。
- **失败原因或未达标风险：** 沿栅格累计的语义坐标会随前一行或远处内容改变，可能让相近空间位置的路由比较变得不稳定。当前实现 `w_p` 权重正常初始化，只有外门为零，不能套用 V16 的双零结论。历史目录多一个 `P`，须确认所用配置。
- **如何复核：** 确认历史 YAML，比较关闭语义位置、仅按行累积、原全栅格累积三种情况下的选块稳定性与门梯度。

### 运行-055

**AIFI-SAGFFN** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-SAGFFN/results.csv)

- **当前曲线（AP）：** e1 0.578% → e7 13.046% → e14 16.950% → e21 19.393% → e27 21.084%。峰值 e27 21.084%，AP50 峰值 e27 35.164%。
- **最近三个不重叠窗口：** e1–e7 均值 8.071%，ΔB/S +0.347 / -0.418 pp；e8–e17 均值 16.064%，ΔB/S +0.293 / -0.348 pp；e18–e27 均值 19.815%，ΔB/S +0.100 / -0.341 pp。
- **判定：** 短程待复核。近阶段差距较小，可做有终点的配对实验；暂无长期反超证据。
- **失败原因或未达标风险：** 这里的显著性没有直接 GT 约束；低对比真目标也可能被判为低响应，使整个 token 的 FFN 隐层共同缩小。27 轮暂不能确认门最终偏向哪种目标。
- **如何复核：** 把门与 P5 上的 GT 投影对齐，分前景、遮挡与背景看增益，再冻结权重设门恒为 1。

### 运行-056

**AIFI-BlockSparseV15** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV15/results.csv)

- **当前曲线（AP）：** e1 0.310% → e7 13.270% → e12 16.108% → e17 17.786% → e23 20.161%。峰值 e23 20.161%，AP50 峰值 e23 33.894%。
- **最近三个不重叠窗口：** e1–e3 均值 3.599%，ΔB/S -0.044 / -0.872 pp；e4–e13 均值 13.701%，ΔB/S +0.410 / -0.225 pp；e14–e23 均值 18.459%，ΔB/S +0.215 / -0.314 pp。
- **判定：** 短程待复核。近阶段差距较小，可做有终点的配对实验；暂无长期反超证据。
- **失败原因或未达标风险：** 预算没有增加，但本块能直接交换的邻居变了：竖直邻居进入块，部分同一行 token 需通过路由连接。早期没有超过 S，不足以判断航拍目标或遮挡的方向分布是否让这项几何变化更合适。
- **如何复核：** 固定权重重放两种块划分；按目标在 P5 投影的长宽和是否跨块，检查同类对象的可见邻域。

### 运行-057

**AIFI-DirectionalRelation** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DirectionalRelation/results.csv)

- **当前曲线（AP）：** e1 0.242% → e7 12.241% → e14 15.852% → e21 18.198% → e27 19.931%。峰值 e27 19.931%，AP50 峰值 e27 34.386%。
- **最近三个不重叠窗口：** e1–e7 均值 7.532%，ΔB/S -0.191 / -0.957 pp；e8–e17 均值 15.161%，ΔB/S -0.609 / -1.251 pp；e18–e27 均值 18.544%，ΔB/S -1.171 / -1.612 pp。
- **判定：** 建议暂停排查。同轮差距从头几轮就在 1 pp 以上并逐窗扩大，幅度明显大于其它 AIFI 变体同期，先查实现与偏置行为再谈训练。
- **失败原因或未达标风险：** 偏置上限 2.0 且初始 0.25；方向对比特征来自 GroupNorm 后的 P4 投影。若方向分与语义 logits 尺度不匹配或偏置过早贴近上限，等价于给注意力加固定结构噪声。日志没有逐头偏置分位数，上述均为待证实假设。
- **如何复核：** 先跑 `max_logit_bias=0` 的退化对照确认等于原生 AIFI 曲线；再记录逐头偏置分布与 top-k 邻居变化。

### 运行-058

**AIFI-BlockSparseV4** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV4/results.csv)

- **当前曲线（AP）：** e1 0.321% → e6 12.002% → e11 15.718% → e17 17.929% → e22 19.701%。峰值 e22 19.701%，AP50 峰值 e22 32.989%。
- **最近三个不重叠窗口：** e1–e2 均值 2.356%，ΔB/S +0.109 / -0.204 pp；e3–e12 均值 12.819%，ΔB/S +0.489 / -0.260 pp；e13–e22 均值 18.109%，ΔB/S +0.259 / -0.294 pp。
- **判定：** 短程待复核。近阶段差距较小，可做有终点的配对实验；暂无长期反超证据。
- **失败原因或未达标风险：** 每头预算相同不代表八个头合起来仍只访问同一批邻块；初始化阶段不同头的投影还会使邻块排序分化。这可能提前消耗原版共享掩码带来的选择性，22 轮不足以判断后期。
- **如何复核：** 对照共享掩码和逐头掩码，统计头间选块交集、八头并集覆盖率、同一图像跨检查点的选块稳定度。

### 运行-059

**HSB-P4BlockSparse** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-HSB-P4BlockSparse/results.csv)

- **当前曲线（AP）：** e1 0.240% → e6 11.279% → e11 15.798% → e16 17.639% → e21 19.422%。峰值 e21 19.422%，AP50 峰值 e21 32.668%。
- **最近三个不重叠窗口：** e1–e1 均值 0.240%，ΔB/S +0.015 / -0.448 pp；e2–e11 均值 11.171%，ΔB/S -0.011 / -0.715 pp；e12–e21 均值 17.809%，ΔB/S +0.347 / -0.231 pp。
- **判定：** 可做短程对照。已有 21 轮，领先基础版但仍落后 S；先完成 P4 开关消融，避免直接长训。
- **失败原因或未达标风险：** P4 的 1×4 条带只覆盖同一行，少量可见块能维持选择性，但可能把跨条带的小目标轮廓交给少数路由边处理。短程领先 B 尚不能区分 P4 真正改善定位与原有 P5 主干维持原水平。
- **如何复核：** 固定 P5 路径，冻结权重关掉 P4 的两条缩放，按目标尺寸比较召回和 AP，并记录 P4 dense-mask 的显存。

### 运行-060

**AIFI-BlockSparseV19** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV19/results.csv)

- **当前曲线（AP）：** e1 0.237% → e6 12.041% → e11 15.871% → e15 17.331% → e20 18.871%。峰值 e20 18.871%，AP50 峰值 e20 31.942%。
- **最近三个不重叠窗口：** e1–e10 均值 10.087%，ΔB/S +0.421 / -0.272 pp；e11–e20 均值 17.416%，ΔB/S +0.345 / -0.250 pp。
- **判定：** 短程待复核。近阶段差距较小，可做有终点的配对实验；暂无长期反超证据。
- **失败原因或未达标风险：** 均衡访问次数与按场景挑选最有用的块是两个目标。若少量关键邻块需要被重复读取，均衡项可能压低其概率。20 轮尚未看到路由偏置和均衡梯度的分量，不能断定确有冲突。
- **如何复核：** 保持学习路由，单独关闭负载均衡项；对比块访问直方图、前景选块比例和偏置门的幅度。

### 运行-061

**AIFI-BlockSparseV11** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV11/results.csv)

- **当前曲线（AP）：** e1 0.502% → e5 10.559% → e10 15.703% → e15 17.399% → e19 18.714%。峰值 e19 18.714%，AP50 峰值 e19 31.863%。
- **最近三个不重叠窗口：** e1–e9 均值 9.511%，ΔB/S +0.435 / -0.291 pp；e10–e19 均值 17.233%，ΔB/S +0.556 / -0.042 pp。
- **判定：** 短程候选。只有 19 轮，最近窗口离 S 很近；如有原检查点和预算，可以优先做一次约 50–60 轮的阶段检查。
- **失败原因或未达标风险：** 这是交互尺度与 P4 路由预算的变化，不能当作同一模型的算子优化结果。高分辨率 P4 更接近小目标，但可见 P4 背景块也增加；目前与 S 很接近，未出现足以确认的失败机制。
- **如何复核：** 先固定同预算的 P4 单因素对照，查 gather 版的实际显存和延迟，并在同轮比较 AP 与小目标定位。

### 运行-062

**AIFI-BlockSparseV18** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV18/results.csv)

- **当前曲线（AP）：** e1 0.818% → e5 10.846% → e9 14.599% → e13 16.903% → e17 17.914%。峰值 e17 17.914%，AP50 峰值 e17 30.489%。
- **最近三个不重叠窗口：** e1–e7 均值 8.187%，ΔB/S +0.464 / -0.302 pp；e8–e17 均值 16.332%，ΔB/S +0.562 / -0.080 pp。
- **判定：** 短程候选。只有 17 轮，近期与 S 接近；值得做阶段对照，不能据此认定将超过 S。
- **失败原因或未达标风险：** 信息流是 P4→P5，P4 的定位细节经 P5 查询聚合后才能走后续金字塔；近于 S 可能是跨尺度路有用，也可能只是门仍小、模型接近原版。17 轮和单次运行分不清。
- **如何复核：** 先记跨尺度门的打开幅度及其前景覆盖；如仍接近 S，可冻结权重关门，对比小目标召回再决定是否延长。

### 运行-063

**AIFI-DHCFFN** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AIFI-DHCFFN/results.csv)

- **当前曲线（AP）：** e1 0.243% → e5 9.636% → e9 14.331% → e14 16.472% → e18 17.773%。峰值 e18 17.773%，AP50 峰值 e18 31.129%。
- **最近三个不重叠窗口：** e1–e8 均值 8.000%，ΔB/S -0.433 / -1.179 pp；e9–e18 均值 16.232%，ΔB/S -0.012 / -0.629 pp。
- **判定：** 短程待观察。近期落后 S，优先完成下述消融，再决定是否延长。
- **失败原因或未达标风险：** 块内四个 token 可能各属于不同目标或背景，共享偏移会迫使它们沿同一方式移动；偏移初始为零不代表整条支路输出为零。18 轮没有 `a2` 或偏移分布，无法从 AP 判定支路学不到。
- **如何复核：** 验证第一步 `a2` 梯度，比较可变形与固定网格 DWConv；按块内 GT 数分析偏移是否真正服务定位。

### 运行-064

**AIFI-ContextCluster** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-ContextCluster/results.csv)

- **当前曲线（AP）：** e1 0.539% → e5 9.995% → e9 14.080% → e12 15.877% → e16 17.185%。峰值 e16 17.185%，AP50 峰值 e16 30.055%。
- **最近三个不重叠窗口：** e1–e6 均值 6.756%，ΔB/S -0.113 / -0.891 pp；e7–e16 均值 15.322%，ΔB/S +0.026 / -0.614 pp。
- **判定：** 短程待观察。近期落后 S，优先完成下述消融，再决定是否延长。
- **失败原因或未达标风险：** 多个空间位置会共享相似中心，孤立目标只占少量 token 时，其信号可能被背景的中心均值淹没；回写时同一软分配也会分摊增量。16 轮没有中心利用率或目标纯度，不能定性为已失败。
- **如何复核：** 按中心统计前景占比、软分配熵与空中心数；保留原版稀疏注意力，只把聚类作为可关闭的补充。

### 运行-065

**AIFI-BlockSparseV7** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV7/results.csv)

- **当前曲线（AP）：** e1 0.785% → e4 8.672% → e7 13.025% → e9 14.689% → e12 16.011%。峰值 e12 16.011%，AP50 峰值 e12 27.699%。
- **最近三个不重叠窗口：** e1–e2 均值 2.411%，ΔB/S +0.164 / -0.148 pp；e3–e12 均值 12.693%，ΔB/S +0.364 / -0.386 pp。
- **判定：** 仅有早期记录。先核对机制是否生效；当前证据不足以判断长训，暂不直接增加完整预算。
- **失败原因或未达标风险：** 块均值不能保留块内的小目标和背景差别；一旦支路门变大，原本被掩码滤掉的背景也会从粗摘要流回。现在只有 12 轮，门可能尚未形成稳定贡献，不能判定这就是落后的原因。
- **如何复核：** 检查 `compress_gate` 和压缩输出相对主支路的范数，固定检查点把门关掉，检验同图 AP 与误检是否变化。

### 运行-066

**AIFI-BlockSparseV12** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV12/results.csv)

- **当前曲线（AP）：** e1 0.279% → e4 8.255% → e7 12.231% → e9 13.857% → e12 15.404%。峰值 e12 15.404%，AP50 峰值 e12 27.466%。
- **最近三个不重叠窗口：** e1–e2 均值 1.931%，ΔB/S -0.316 / -0.628 pp；e3–e12 均值 12.068%，ΔB/S -0.261 / -1.010 pp。
- **判定：** 仅有早期记录。先核对机制是否生效；当前证据不足以判断长训，暂不直接增加完整预算。
- **失败原因或未达标风险：** 累计概率反映的是特征相似度分布，并不测量该块有多少目标需要上下文。相似度越平坦就可能多取块，容易给背景更多预算；12 轮未记录实际选块数量分布。
- **如何复核：** 同一 P5 输入比对固定与自适应路由，按前景/背景块画选块数量和候选命中分布，再看是否值得继续。

### 运行-067

**HSB-P4Anchor** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-HSB-P4Anchor/results.csv)

- **当前曲线（AP）：** e1 0.255% → e2 3.447% → e3 5.585% → e4 8.039% → e5 9.821%。峰值 e5 9.821%，AP50 峰值 e5 17.982%。
- **最近三个不重叠窗口：** e1–e5 均值 5.429%，ΔB/S -0.486 / -1.315 pp。
- **判定：** 记录未成熟。只有 5 轮，优先核对门值与环境，暂不安排长训。
- **失败原因或未达标风险：** P5 锚是粗摘要，可能给 P4 提供语义，也可能把多个背景/目标混进同一锚。只有 5 轮，无法判断锚门是否已经起作用；也无法把早期差距从 P4 支路、锚点和初始化差异中分离。
- **如何复核：** 先看两条 P4 缩放和锚门是否有梯度；若要验证锚点，复用 P4BlockSparse 的同轮设置，只切换 `anchor_grid`。

### 运行-068

**DSAW-v4** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-DSAW-v4/results.csv)

- **当前曲线（AP）：** e1 0.632% → e79 28.258% → e158 31.071% → e237 31.512% → e315 31.930%。峰值 e309 32.046%，AP50 峰值 e309 51.713%。
- **最近三个不重叠窗口：** e286–e295 均值 31.856%，ΔB/S +0.138 / -0.092 pp；e296–e305 均值 31.849%，ΔB/S +0.161 / -0.251 pp；e306–e315 均值 31.945%，ΔB/S +0.334 / +0.079 pp。
- **判定：** 最强复验候选。不是结构训练失败，也未超过 S 的历史 AP 峰值；先复验再追加预算。
- **失败原因或未达标风险：** 第 309 轮比 S 同轮高 0.165 pp，末轮同轮仍高 0.130 pp，但历史 AP 峰值低 S 0.143 pp，末 20 轮均值也低 0.086 pp。优势集中在某段训练，单次不能认定已反超；较好的结果与分段几何权重一致，未隔离各损失贡献。
- **如何复核：** 优先固定相同初始化、数据、预算和至少 3 个配对 seed，重跑 B、S、B+DSAW-v4，再消融混合门和 IoU 减权；有稳定收益才测 S+DSAW-v4。

### 运行-069

**DSAW-v4-Edge** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-DSAW-v4-Edge/results.csv)

- **当前曲线（AP）：** e310 32.020% → e320 31.829% → e330 31.784% → e340 31.785% → e350 31.854%。峰值 e310 32.020%，AP50 峰值 e310 51.746%。
- **最近三个不重叠窗口：** e321–e330 均值 31.899%，ΔB/S +0.232 / +0.103 pp；e331–e340 均值 31.778%，ΔB/S +0.056 / -0.130 pp；e341–e350 均值 31.889%，ΔB/S +0.053 / -0.027 pp。
- **判定：** 值得复验。与 [DSAW-v4](#运行-068) 并列超过 B 历史峰值（两者峰值同为 32.046%），近三窗对 S 的差距在 ±0.13 pp 内摆动并有领先轮记录；是本批最接近 S 的路线之一。
- **失败原因或未达标风险：** 峰值仍差 S 0.143 pp，末轮又落到 S 之下 0.030 pp；门控窗口（短边 8–16 px、IoU 0.60–0.85）限制作用面，触发率无日志。续训重复行使 e310–e343 的曲线可信度略降，但峰值与末段取值一致。
- **如何复核：** 与 v4 配对复跑只切边损失；记录触发框数、按短边分桶的 AP75；复跑时避免中断重启以免再出现重复行。

### 运行-070

**DSAW-CandidateFocus** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-CandidateFocus/results.csv)

- **当前曲线（AP）：** e1 0.507% → e75 28.448% → e150 31.083% → e225 31.798% → e299 31.708%。峰值 e208 31.938%，AP50 峰值 e198 51.385%。
- **最近三个不重叠窗口：** e270–e279 均值 31.825%，ΔB/S +0.082 / -0.188 pp；e280–e289 均值 31.682%，ΔB/S +0.004 / -0.155 pp；e290–e299 均值 31.706%，ΔB/S -0.000 / -0.335 pp。
- **判定：** 值得复验。历史峰值距 B 仅 0.005 pp、距 S 0.251 pp，e270–e289 曾连续整窗领先 B 且对 S 缺口收窄到 0.15–0.19 pp；候选聚焦是本批损失里最强的信号。
- **失败原因或未达标风险：** 候选项在 e161–e221 退场后增益没有保持——e290–e299 对 B 回到持平，退场调度可能过早，或增益依赖早期监督形成的表示。三项新增监督同时开，退场后的净效应无法归因。
- **如何复核：** 延到 350 轮观察退场后走势；或对照“不退场”版本。记录辅助分配与原生 Hungarian 的分歧率、聚焦项触发率与 AP75。

### 运行-071

**MGIoU-HBB-IoUScale** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-MGIoU-HBB-IoUScale/results.csv)

- **当前曲线（AP）：** e1 0.437% → e81 28.644% → e161 31.129% → e242 31.609% → e322 31.503%。峰值 e281 31.879%，AP50 峰值 e292 51.313%。
- **最近三个不重叠窗口：** e293–e302 均值 31.768%，ΔB/S +0.060 / -0.323 pp；e303–e312 均值 31.615%，ΔB/S -0.009 / -0.325 pp；e313–e322 均值 31.558%，ΔB/S -0.035 / -0.252 pp。
- **判定：** 建议收档。e281 峰值高于 B 同期并几乎追平 S（+0.077 pp），但末三窗回落到 −0.25 pp 左右且未恢复；作为 IoU 加权 MGIoU 的对照留存。
- **失败原因或未达标风险：** 高 IoU 加权让已较好的框获得更多梯度，可能挤占难例学习；与 X2 末段回落形态相似。没有逐框权重分布日志，无法确认加权实际落点。
- **如何复核：** 对照 max_scale 2.0、iou_high 0.85；记录实际权重分布与按 IoU 桶的 AP，确认增益框占比。

### 运行-072

**InnerInterpIoU** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-InnerInterpIoU/results.csv)

- **当前曲线（AP）：** e1 0.443% → e75 28.390% → e150 30.853% → e225 31.429% → e299 31.694%。峰值 e280 31.870%，AP50 峰值 e281 51.172%。
- **最近三个不重叠窗口：** e270–e279 均值 31.697%，ΔB/S -0.046 / -0.317 pp；e280–e289 均值 31.773%，ΔB/S +0.095 / -0.064 pp；e290–e299 均值 31.675%，ΔB/S -0.031 / -0.366 pp。
- **判定：** 建议收档。270 轮没有观察到后程反超趋势。
- **失败原因或未达标风险：** 插值和收缩辅助框改变了真实框位移对应的梯度，可能帮助某些重叠区间，却不能补回候选漏选。270 轮仍低于 B 的峰值，近三个窗口对 S 从 −0.383 扩至 −0.582 pp；训练几何项数值和 GIoU 不宜横比。
- **如何复核：** 分 IoU 桶和 GT 尺寸对照纯 GIoU、纯插值和辅助框项，检查高 IoU 段是否有足够的精修梯度。

### 运行-073

**JitteringIoU** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-JitteringIoU/results.csv)

- **当前曲线（AP）：** e1 0.545% → e87 29.096% → e172 31.022% → e257 31.406% → e343 31.452%。峰值 e320 31.760%，AP50 峰值 e320 51.402%。
- **最近三个不重叠窗口：** e314–e323 均值 31.648%，ΔB/S +0.052 / -0.162 pp；e324–e333 均值 31.605%，ΔB/S -0.093 / -0.205 pp；e334–e343 均值 31.584%，ΔB/S -0.152 / -0.338 pp。
- **判定：** 建议收档。e320 峰值曾与 S 几乎打平（−0.030 pp），但末段回落且从未持续领先；作为“抖动增强几何目标”的对照留存。
- **失败原因或未达标风险：** 取九个抖动尺寸的最优目标等于放宽几何约束（总能找到更优 GT），可能降低精确定位压力；日志没有 AP75 与九方向选择分布。峰值在中后段、末段走低，不能区分过拟合与目标错位。
- **如何复核：** ratio 0.05/0.15 对照；记录最优抖动方向的选取分布与 AP75、按 IoU 桶的定位误差。

### 运行-074

**DSAW-v7** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-DSAW-v7/results.csv)

- **当前曲线（AP）：** e1 0.541% → e71 27.576% → e141 30.562% → e210 31.309% → e280 31.401%。峰值 e259 31.745%，AP50 峰值 e259 51.294%。
- **最近三个不重叠窗口：** e251–e260 均值 31.592%，ΔB/S -0.118 / -0.344 pp；e261–e270 均值 31.555%，ΔB/S -0.285 / -0.549 pp；e271–e280 均值 31.509%，ΔB/S -0.222 / -0.478 pp。
- **判定：** 建议收档。继续当前 280 轮轨迹优先级低于复验 v4。
- **失败原因或未达标风险：** 质量预热避免初始化时立即介入，但中期仍会改变哪些 query 被当成正样本，可能改变分类分数与精确定位的耦合。280 轮峰值和近期均低于 S；历史配置不全，不能把全部差距归给 matcher。
- **如何复核：** 配对复跑 v4 与 v7，仅切换匹配器，记录阶段性 NWD 权重、匹配翻转和不同尺寸的 AP75。

### 运行-075

**SQA** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SQA/results.csv)

- **当前曲线（AP）：** e1 0.513% → e75 27.772% → e148 30.864% → e221 31.479% → e295 31.617%。峰值 e289 31.741%，AP50 峰值 e282 50.933%。
- **最近三个不重叠窗口：** e266–e275 均值 31.545%，ΔB/S -0.248 / -0.513 pp；e276–e285 均值 31.648%，ΔB/S -0.025 / -0.227 pp；e286–e295 均值 31.637%，ΔB/S -0.081 / -0.311 pp。
- **判定：** 短查可延。近两窗对 S 缺口从 −0.51 收到 −0.23 pp，但全程从未领先 S；如续到 350 轮，须满足最近 10 轮 ΔS ≥ −0.20 pp，否则收档。
- **失败原因或未达标风险：** 质量对齐同时改分类目标与回归目标两种混合；欠置信提升项只作用于正样本，可能整体推高分数均值改变排序。e289 峰值后 6 轮回落，收窄趋势尚未跨过“领先 S”的证据门槛。
- **如何复核：** 关 cls_gain 只留 reg_mix 的单开关消融；按尺寸分桶记录欠置信修正触发率与 AP75。

### 运行-076

**NeighborOverlap** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-NeighborOverlap/results.csv)

- **当前曲线（AP）：** e1 0.609% → e88 28.488% → e175 30.972% → e263 31.349% → e350 31.357%。峰值 e308 31.662%，AP50 峰值 e342 51.059%。
- **最近三个不重叠窗口：** e321–e330 均值 31.413%，ΔB/S -0.253 / -0.382 pp；e331–e340 均值 31.480%，ΔB/S -0.242 / -0.428 pp；e341–e350 均值 31.501%，ΔB/S -0.335 / -0.415 pp。
- **判定：** 收档。该运行实际续满 350 轮，确认未追上 S：全程峰值 31.662% 比 S 峰值低 0.527 pp，末段四个十轮窗对 S 的缺口稳定在 0.4 pp 左右。保留此结果作为训练期邻框约束的消融。
- **失败原因或未达标风险：** 惩罚只作用于已有较准匹配的合格邻居对，对漏选、错类和低 IoU 框没有直接约束。整体 R 对 B 略升、P 下降，净 AP 收益很小；CSV 没有有效对数、损失触发率或拥挤子集指标，尚不能确认是覆盖面窄还是误检变化抵消了收益。
- **如何复核：** 用同设置 `max_weight=0` 配对，记录合格对数、惩罚触发率、密集小目标 AP75、重复框与误检；若目标改为测试它与 S 是否互补，另做 S + 同一损失的独立消融。
- **复盘更新（2026-11-29）：** 续训至 e350（11-09 时本地只见 e170）。e170 附近的同轮领先在长训中没有兑现：e308 峰值后一路回落，末窗对 B 也转为落后；停训建议被证实。

### 运行-077

**DSAW-v4-IoUOnly** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v4-IoUOnly/results.csv)

- **当前曲线（AP）：** e1 0.386% → e66 27.849% → e131 30.369% → e196 31.107% → e261 31.333%。峰值 e238 31.449%，AP50 峰值 e238 51.069%。
- **最近三个不重叠窗口：** e232–e241 均值 31.319%，ΔB/S -0.231 / -0.744 pp；e242–e251 均值 31.260%，ΔB/S -0.325 / -0.694 pp；e252–e261 均值 31.281%，ΔB/S -0.447 / -0.667 pp。
- **判定：** 建议收档。峰值 31.449% 比 [DSAW-v4](#运行-068) 的 32.046% 低 0.597 pp，说明 v4 的分类质量目标贡献了主要增益；对 S 缺口 0.7 pp 无收窄。
- **失败原因或未达标风险：** 该消融证明方向而非机制：IoUOnly 同时保留 v4 匹配与框混合，分类梯度分布回到原生，峰值差也可能部分来自质量目标与匹配的耦合。三窗差距稳定，非收敛速度问题。
- **如何复核：** 与 v4 配对复跑确认峰值差可复现；记录 VFL 目标质量分布与 v4 质量目标的差异。

### 运行-078

**WHRatioAux** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-WHRatioAux/results.csv)

- **当前曲线（AP）：** e1 0.757% → e59 26.964% → e117 30.136% → e176 31.013% → e234 31.192%。峰值 e216 31.376%，AP50 峰值 e218 50.832%。
- **最近三个不重叠窗口：** e205–e214 均值 31.193%，ΔB/S -0.170 / -0.553 pp；e215–e224 均值 31.299%，ΔB/S -0.049 / -0.454 pp；e225–e234 均值 31.214%，ΔB/S -0.211 / -0.735 pp。
- **判定：** 建议停训。234 轮对 S 缺口 0.6–0.8 pp 无收窄；与其它单点几何辅助一样没有显示独立收益。
- **失败原因或未达标风险：** 尺寸门把辅助损失集中在中小目标，但梯度有界意味着大失真时修正缓慢；对 B 的窗口均值在峰值后由正转负。日志没有门开启比例与梯度范数，门设计是否生效待证实。
- **如何复核：** 记录尺寸门开启比例、辅助项梯度占比；对照去掉尺寸门的版本，按短边分桶测 AP75。

### 运行-079

**GCD** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-GCD/results.csv)

- **当前曲线（AP）：** e1 0.550% → e53 26.685% → e104 29.672% → e155 30.532% → e207 30.875%。峰值 e198 31.182%，AP50 峰值 e198 50.762%。
- **最近三个不重叠窗口：** e178–e187 均值 31.036%，ΔB/S +0.003 / -0.593 pp；e188–e197 均值 31.060%，ΔB/S -0.237 / -0.618 pp；e198–e207 均值 31.075%，ΔB/S -0.301 / -0.715 pp。
- **判定：** 建议停训。207 轮对 S 缺口稳定 0.6–0.7 pp，对 B 也无领先；仓库另备 GCD-IoUScale 与 GCD-X2 配置但未见训练记录，先不投入。
- **失败原因或未达标风险：** 高斯归一化把小框误差放大到与 IoU 同量级，同时改变大框的梯度权重；若小目标受益被大目标损失抵消，总量上看不出收益。没有按尺寸分桶数据，此解释待证实。
- **如何复核：** 按尺寸分桶记录 AP75；若续做，先跑 GCD-IoUScale（按 IoU 调权）与 GCD-X2（加权）的同预算对照。

### 运行-080

**CrossLayerBoxDistill** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-CrossLayerBoxDistill/results.csv)

- **当前曲线（AP）：** e1 0.605% → e43 25.030% → e86 28.965% → e129 30.380% → e171 30.984%。峰值 e162 31.017%，AP50 峰值 e162 50.352%。
- **最近三个不重叠窗口：** e142–e151 均值 30.661%，ΔB/S +0.003 / -0.651 pp；e152–e161 均值 30.875%，ΔB/S +0.095 / -0.605 pp；e162–e171 均值 30.962%，ΔB/S +0.139 / -0.493 pp。
- **判定：** 可短查。同轮稳定高于 B，对 S 缺口三个窗口从 −0.65 收到 −0.49 pp，且蒸馏全量段（e158 起）刚开始；允许续到 **e200**，若最近 10 轮 ΔS 仍 > −0.40 pp 则停。
- **失败原因或未达标风险：** 蒸馏边要求层间同 GT 且 IoU 差落入窄窗，触发率未知；教师边 detach 后的目标投影区间可能过窄，修正幅度有限。对 S 的剩余缺口也可能来自中间层自身质量而非蒸馏无效。
- **如何复核：** 记录每批蒸馏边触发数、双向占比与教师边被投影的比例；对照只开 final→intermediate 单向的版本。

### 运行-081

**ShapeIoU** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-ShapeIoU/results.csv)

- **当前曲线（AP）：** e1 0.798% → e41 24.162% → e81 28.160% → e120 30.230% → e160 30.801%。峰值 e155 30.966%，AP50 峰值 e151 50.227%。
- **最近三个不重叠窗口：** e131–e140 均值 30.546%，ΔB/S +0.211 / -0.450 pp；e141–e150 均值 30.726%，ΔB/S +0.069 / -0.552 pp；e151–e160 均值 30.889%，ΔB/S +0.148 / -0.582 pp。
- **判定：** 建议暂停当前设置。保留它对基础版的同轮收益，优先查受益类别。
- **失败原因或未达标风险：** 对窄或扁框强调不同方向有合理性，但航拍标注、遮挡和裁切也会改变框长宽比；按该比例放大惩罚未必改善真实边界。160 轮仍略胜 B 的同期均值，却没有追上 S。
- **如何复核：** 按长宽比分桶比较 AP75、中心误差和长短边相对误差，单独消融 `shape_scale`。

### 运行-082

**MGIoU-HBB-X2** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-MGIoU-HBB-X2/results.csv)

- **当前曲线（AP）：** e1 0.308% → e36 23.887% → e71 27.980% → e105 29.658% → e140 30.764%。峰值 e140 30.764%，AP50 峰值 e136 49.978%。
- **最近三个不重叠窗口：** e111–e120 均值 30.177%，ΔB/S +0.287 / -0.273 pp；e121–e130 均值 30.407%，ΔB/S +0.292 / -0.247 pp；e131–e140 均值 30.621%，ΔB/S +0.286 / -0.375 pp。
- **判定：** 短查可延。连续三个整窗 10/10 领先 B，是损失组里同轮最好的短程信号之一；允许续到 **e200**，条件是最近 10 轮对 S 的缺口收进 −0.30 pp 以内，否则收档。
- **失败原因或未达标风险：** 几何加倍挤占分类梯度份额；对 S 的缺口在 −0.24 至 −0.40 pp 间波动、无收窄趋势。140 轮不足以判断长训上限，且基础版（X1）在 e63 后转负的形态可能重现。
- **如何复核：** 延训同时记录 cls/giou 损失占比；与 X4 对照增益是否单调，与 X1 对照 e140 后是否同样回落。

### 运行-083

**BQG-VFL** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-BQG-VFL/results.csv)

- **当前曲线（AP）：** e1 0.771% → e41 23.372% → e81 27.875% → e120 29.180% → e160 30.055%。峰值 e160 30.055%，AP50 峰值 e160 49.098%。
- **最近三个不重叠窗口：** e131–e140 均值 29.662%，ΔB/S -0.673 / -1.334 pp；e141–e150 均值 29.809%，ΔB/S -0.848 / -1.468 pp；e151–e160 均值 29.919%，ΔB/S -0.821 / -1.552 pp。
- **判定：** 建议停训。88 轮继续涨分也没有追近 BlockSparse 的证据。
- **失败原因或未达标风险：** 平均权重不变仍会重分配梯度；得分与 IoU 偏差大可能来自困难目标，也可能来自抖动框或噪声。第 59–88 轮的三个十轮窗口对 S 依次约 −1.016、−1.051、−1.044 pp，差距未持续缩小；没有分桶校准曲线可证明是校准变差。
- **如何复核：** 配对训练只将 `lambda_max=0`；同时比较按尺寸的分数–IoU 关系、Brier 误差、排序和召回，不用总分类 loss 单独判断。

### 运行-084

**DSAW** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-DSAW/results.csv)

- **当前曲线（AP）：** e1 0.330% → e19 18.628% → e38 24.055% → e57 26.617% → e75 28.242%。峰值 e75 28.242%，AP50 峰值 e75 46.029%。
- **最近三个不重叠窗口：** e46–e55 均值 25.970%，ΔB/S +0.441 / -0.153 pp；e56–e65 均值 27.024%，ΔB/S +0.334 / -0.173 pp；e66–e75 均值 27.784%，ΔB/S +0.175 / -0.407 pp。
- **判定：** 有阶段性信号。尚未追平 S，完成同轮消融后再考虑延长。
- **失败原因或未达标风险：** 持续降低几何权重可能让框在后段缺少精修，即使分类和召回有收益。最近三段对 S 的差距由约 −0.153 扩至 −0.407 pp，不能据此单独断定 L1 或 GIoU 是主要限制。
- **如何复核：** 分别设 `alpha=0` 与 `beta=0` 做配对，检查微小目标得分、AP50 和较严阈值定位。

### 运行-085

**DSAW-v4-IoUOnly-TCR** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v4-IoUOnly-TCR/results.csv)

- **当前曲线（AP）：** e1 0.379% → e19 18.841% → e37 24.311% → e55 26.768% → e73 28.136%。峰值 e73 28.136%，AP50 峰值 e73 45.579%。
- **最近三个不重叠窗口：** e44–e53 均值 25.963%，ΔB/S +0.725 / +0.052 pp；e54–e63 均值 27.193%，ΔB/S +0.704 / +0.215 pp；e64–e73 均值 27.930%，ΔB/S +0.471 / -0.083 pp。
- **判定：** 可短查。前 63 轮曾整窗领先 S（e54–e63 均值 +0.215 pp），e64–e73 回落到 −0.083 pp；允许续到 **e100**，条件是最近 10 轮 ΔS ≥ −0.10 pp 且不落后 B，否则停训。达到后结合 AP 阈值分布再决定是否加预算。
- **失败原因或未达标风险：** TCR 升温后领先幅度反而收窄，可能排序正则在分数分布成形后与 VFL 目标冲突；rank/cross 的触发量没有日志，领先段也可能主要来自 IoUOnly 底座。
- **如何复核：** 对照 rank_gain=0 只留 cross、cross_gain=0 只留 rank；记录两方向触发数、跨阈值修正幅度与 AP50–AP75 区间表现。

### 运行-086

**MGIoU-HBB** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-MGIoU-HBB/results.csv)

- **当前曲线（AP）：** e1 0.660% → e19 19.140% → e37 23.837% → e54 26.296% → e72 27.591%。峰值 e72 27.591%，AP50 峰值 e72 46.133%。
- **最近三个不重叠窗口：** e43–e52 均值 25.491%，ΔB/S +0.403 / -0.294 pp；e53–e62 均值 26.595%，ΔB/S +0.214 / -0.282 pp；e63–e72 均值 27.325%，ΔB/S -0.053 / -0.595 pp。
- **判定：** 短程待复核。前两个整窗 10/10 领先 B，e63–e72 转为持平略负；对 S 一直落后约 0.6–0.75 pp。领先转平的转折没有配置变化对应。
- **失败原因或未达标风险：** 投影 1D GIoU 对细长目标与 2D IoU 的梯度行为不同；转折可能是训练中期自然衰减或损失权重失衡。72 轮没有两投影项的梯度范数记录。
- **如何复核：** 与 X2/X4 版本同预算对照；记录水平/垂直两项的损失与梯度占比，按长宽比分桶测 AP75。

### 运行-087

**X078-SizeQ** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X078-SizeQ/results.csv)

- **当前曲线（AP）：** e1 0.294% → e19 18.164% → e37 23.253% → e56 25.914% → e74 27.304%。峰值 e74 27.304%，AP50 峰值 e74 45.442%。
- **最近三个不重叠窗口：** e45–e54 均值 25.059%，ΔB/S -0.325 / -0.959 pp；e55–e64 均值 26.172%，ΔB/S -0.418 / -0.919 pp；e65–e74 均值 26.955%，ΔB/S -0.581 / -1.146 pp。
- **判定：** 建议停训。74 轮对 S 缺口仍在 1 pp 以上且窗口没有收窄，对 B 也由接近转为落后。
- **失败原因或未达标风险：** 上调小目标 q 等价于对这些正样本加权，但分类分数分布同时影响排序与 VFL 目标，大目标的相对权重被压低；早期落后可能来自这个再平衡。没有按尺寸分桶的 AP 日志，方向性收益无法确认。
- **如何复核：** 按 GT 尺寸分桶记录 AP50/AP75；对照只对短边 ≤16 px 的目标上调、β 减半。

### 运行-088

**FocalerInterpIoU** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-FocalerInterpIoU/results.csv)

- **当前曲线（AP）：** e1 0.446% → e14 16.011% → e27 20.439% → e41 23.481% → e54 25.362%。峰值 e54 25.362%，AP50 峰值 e54 42.211%。
- **最近三个不重叠窗口：** e25–e34 均值 21.107%，ΔB/S -0.712 / -1.264 pp；e35–e44 均值 23.225%，ΔB/S -0.586 / -1.385 pp；e45–e54 均值 24.677%，ΔB/S -0.707 / -1.341 pp。
- **判定：** 建议暂缓续训。当前阶段仍落后 S，验证原因比单纯延长更有价值。
- **失败原因或未达标风险：** 直接 IoU 在主项和辅助项中抵消，剩下插值 IoU 与被截断的 Focaler IoU。阈值以外失去 Focaler 的直接梯度；低重叠时插值框还更接近预测框，可能使两路都难以有效纠偏。54 轮对 S 的最近三段均落后超过 1 pp，仍需实测各 IoU 桶的梯度。
- **如何复核：** 固定这一版插值公式，只开关 Focaler 项，再记录阈值外样本数、中心/宽高梯度与 AP75。

### 运行-089

**DSAW-v5** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-DSAW-v5/results.csv)

- **当前曲线（AP）：** e1 0.472% → e12 16.115% → e23 20.073% → e34 23.123% → e45 25.210%。峰值 e45 25.210%，AP50 峰值 e45 41.783%。
- **最近三个不重叠窗口：** e16–e25 均值 19.154%，ΔB/S +0.155 / -0.333 pp；e26–e35 均值 22.280%，ΔB/S +0.193 / -0.373 pp；e36–e45 均值 24.301%，ΔB/S +0.338 / -0.479 pp。
- **判定：** 有阶段性信号。尚未追平 S，完成同轮消融后再考虑延长。
- **失败原因或未达标风险：** NWD 在不重叠时仍能区分中心/尺度接近度，但对已经重叠的小框继续混合，可能改变原本有区分力的形状排序。45 轮领先 B、落后 S，不能从该轨迹断言 NWD 总是有害。
- **如何复核：** 同样的 v4 权重和批数据，对比 matcher 开关后匹配翻转率、翻转前后 IoU，并按是否重叠分桶。

### 运行-090

**VBGK** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-VBGK/results.csv)

- **当前曲线（AP）：** e1 0.355% → e13 16.106% → e26 19.958% → e39 22.844% → e51 24.619%。峰值 e51 24.619%，AP50 峰值 e51 41.003%。
- **最近三个不重叠窗口：** e22–e31 均值 20.058%，ΔB/S -0.933 / -1.432 pp；e32–e41 均值 22.281%，ΔB/S -1.031 / -1.775 pp；e42–e51 均值 23.940%，ΔB/S -0.991 / -1.713 pp。
- **判定：** 建议停训。VBL 调度 e41 后差距没有收窄迹象；四机制无法归因，先做成分消融。
- **失败原因或未达标风险：** e22–e41 已落后 1.4–1.8 pp，此时 VBL 尚在爬坡、排序与 margin 全程生效；组合里任一成分都可能造成早期伤害。日志没有各机制的触发统计，以上为源码行为加走势推断。
- **如何复核：** 每次只开一个机制（VBL-only、GCA-only、rank-only、低 IoU 包络-only）短程对照；记录 margin 触发分布与排序对的样本量。

### 运行-091

**PEQVFL** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-PEQVFL/results.csv)

- **当前曲线（AP）：** e1 0.351% → e12 16.010% → e23 19.515% → e34 22.078% → e45 23.816%。峰值 e45 23.816%，AP50 峰值 e45 40.428%。
- **最近三个不重叠窗口：** e16–e25 均值 18.579%，ΔB/S -0.420 / -0.908 pp；e26–e35 均值 21.305%，ΔB/S -0.782 / -1.348 pp；e36–e45 均值 23.160%，ΔB/S -0.802 / -1.619 pp。
- **判定：** 建议暂缓续训。当前阶段仍落后 S，验证原因比单纯延长更有价值。
- **失败原因或未达标风险：** 同一个像素级位移占小框宽高的比例更大，即使真匹配较好，扰动期望也可能压低精确小框的目标分数，削弱定位质量的排序区分。45 轮三段差距扩大，不能仅凭相关性判定这一机制。
- **如何复核：** 冻结预测框按面积统计 `q_expected−q_raw` 和排名翻转，配对比较 `beta=0` 与不同位移幅度。

### 运行-092

**SDLoss** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SDLoss/results.csv)

- **当前曲线（AP）：** e1 0.783% → e9 15.188% → e17 18.070% → e26 20.956% → e34 23.213%。峰值 e34 23.213%，AP50 峰值 e34 38.661%。
- **最近三个不重叠窗口：** e5–e14 均值 14.817%，ΔB/S +0.742 / +0.118 pp；e15–e24 均值 19.005%，ΔB/S +0.380 / -0.127 pp；e25–e34 均值 22.037%，ΔB/S +0.218 / -0.334 pp。
- **判定：** 短程待复核。近阶段差距较小，可做有终点的配对实验；暂无长期反超证据。
- **失败原因或未达标风险：** 极小框更重中心纠偏、形状项相对减弱，可能有利于过低 IoU 阈值，却不一定利于宽高精修。第 5–14 轮曾领先 S，之后转负；仅 34 轮，且没有 AP75 分析。
- **如何复核：** 确认几何增强后的像素面积统计；比较面积小于 81 px² 与其它框的中心和尺寸误差，再判断是否延长。

### 运行-093

**InnerInterpIoUDSAW3** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-InnerInterpIoUDSAW3/results.csv)

- **当前曲线（AP）：** e1 0.527% → e9 14.566% → e17 17.955% → e25 20.550% → e33 22.627%。峰值 e33 22.627%，AP50 峰值 e33 38.253%。
- **最近三个不重叠窗口：** e4–e13 均值 13.540%，ΔB/S +0.248 / -0.386 pp；e14–e23 均值 18.422%，ΔB/S +0.179 / -0.350 pp；e24–e33 均值 21.498%，ΔB/S -0.052 / -0.585 pp。
- **判定：** 短程待观察。近期落后 S，优先完成下述消融，再决定是否延长。
- **失败原因或未达标风险：** 比例 0.8 的辅助框已重塑高重叠样本梯度，再乘几何减权可能进一步减少严格定位的信号。33 轮最近对 S 的差距增大，还没有只对 L1 减权的对照。
- **如何复核：** 固定分类权重和回归度量，把 IoU 项减权单独取消，再按 IoU 桶对比；这也是与 DSAW-v4 对照时要隔离的变量。

### 运行-094

**DSAW-v4-GIOU** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v4-GIOU/results.csv)

- **当前曲线（AP）：** e1 0.800% → e10 14.984% → e19 18.021% → e27 20.490% → e36 22.545%。峰值 e36 22.545%，AP50 峰值 e36 38.610%。
- **最近三个不重叠窗口：** e7–e16 均值 15.241%，ΔB/S -0.054 / -0.695 pp；e17–e26 均值 18.799%，ΔB/S -0.563 / -1.024 pp；e27–e36 均值 21.623%，ΔB/S -0.723 / -1.299 pp。
- **判定：** 建议停训。36 轮持续落后且差距扩大；该消融反向支持 v4 保留混合几何目标的设定。
- **失败原因或未达标风险：** 纯 GIoU 在低重叠小框上梯度弱、IoU=0 时无交集梯度，v4 的 blend/inner 设计正是针对这一点。没有按 IoU 分桶的损失/梯度日志，以上是源码可确认行为加走势推断。
- **如何复核：** 与 v4 原版同轮曲线并排确认几何项的差距幅度；按 IoU 桶记录几何项梯度范数。

### 运行-095

**DSAW-v2** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-DSAW-v2/results.csv)

- **当前曲线（AP）：** e1 0.739% → e8 13.741% → e15 17.313% → e22 19.839% → e29 21.968%。峰值 e29 21.968%，AP50 峰值 e29 36.779%。
- **最近三个不重叠窗口：** e1–e9 均值 9.293%，ΔB/S +0.217 / -0.509 pp；e10–e19 均值 17.051%，ΔB/S +0.374 / -0.224 pp；e20–e29 均值 20.562%，ΔB/S +0.181 / -0.283 pp。
- **判定：** 短程待复核。近阶段差距较小，可做有终点的配对实验；暂无长期反超证据。
- **失败原因或未达标风险：** 平方后增益集中在最小的一批框，稍大的目标可能几乎不受益；数据分布是否与这段权重匹配，不能由全局 AP 确定。29 轮能说明早期领先 B，尚不足以比较长期几何恢复。
- **如何复核：** 记录按 GT 尺寸的实际权重和样本数；固定其余项，只比较 `lam_pow=1` 与 2，并另测动态几何减权。

### 运行-096

**ASIoUInnerIoU** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-ASIoUInnerIoU/results.csv)

- **当前曲线（AP）：** e1 0.696% → e8 14.766% → e15 17.625% → e22 19.420% → e29 21.589%。峰值 e29 21.589%，AP50 峰值 e29 36.202%。
- **最近三个不重叠窗口：** e1–e9 均值 9.827%，ΔB/S +0.751 / +0.025 pp；e10–e19 均值 17.456%，ΔB/S +0.779 / +0.181 pp；e20–e29 均值 20.204%，ΔB/S -0.177 / -0.641 pp。
- **判定：** 短程待观察。近期落后 S，优先完成下述消融，再决定是否延长。
- **失败原因或未达标风险：** 放大的辅助框会让低重叠小框更早获得交集梯度，也可能减小对真实边界的约束；ASIoU 的额外项同时改变中心和尺度更新。第 10–19 轮略超 S，最近转为落后，不能分出哪项产生转折。
- **如何复核：** 先只换 ASIoU、不放大辅助框，再固定 ASIoU 对照比例 1.0/1.25；按 IoU 桶测梯度和 AP75。

### 运行-097

**GBC** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-GBC/results.csv)

- **当前曲线（AP）：** e1 0.327% → e10 14.978% → e19 17.241% → e29 19.499% → e38 20.879%。峰值 e38 20.879%，AP50 峰值 e38 34.989%。
- **最近三个不重叠窗口：** e9–e18 均值 15.941%，ΔB/S -0.302 / -0.919 pp；e19–e28 均值 18.378%，ΔB/S -1.678 / -2.125 pp；e29–e38 均值 20.144%，ΔB/S -2.641 / -3.271 pp。
- **判定：** 建议停训排查。对 B 的差距从 e9–e18 的 −0.30 pp 扩大到 −2.64 pp，编码器监督替换在训练中期产生累积伤害。
- **失败原因或未达标风险：** 互斥分配强制每个 GT 独占一条网格边，会稀疏化编码器正样本并改变其监督分布；geom 与 slot 两项同时改。起点差距小、逐窗扩大是替换有害的特征形态，但具体伤害路径（候选召回或分数排序）没有日志可查。
- **如何复核：** 只开 geom_gain 或只开 slot_gain 的短程对照；记录每图被分配网格边数与 Top-K 前候选的 GT 覆盖率。

### 运行-098

**MGIoU-HBB-X4** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-MGIoU-HBB-X4/results.csv)

- **当前曲线（AP）：** e1 0.631% → e7 12.660% → e14 16.255% → e21 18.525% → e27 20.257%。峰值 e27 20.257%，AP50 峰值 e27 35.162%。
- **最近三个不重叠窗口：** e1–e7 均值 7.695%，ΔB/S -0.029 / -0.794 pp；e8–e17 均值 15.671%，ΔB/S -0.099 / -0.741 pp；e18–e27 均值 18.940%，ΔB/S -0.776 / -1.217 pp。
- **判定：** 建议停训。四倍增益从一开始就落后且窗口差距扩大（−0.741 → −1.217 pp），与 X2 的同轮领先相反，说明增益并非单调有益。
- **失败原因或未达标风险：** 四倍几何损失在早期主导总梯度，分类学习与匹配质量可能被拖后；27 轮信号方向已经明确，无需长训验证。
- **如何复核：** 若继续该线，只测 X1.5/X2 并记录损失占比；不再投入 X4。

### 运行-099

**InterpIoU** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-InterpIoU/results.csv)

- **当前曲线（AP）：** e1 0.331% → e6 11.425% → e11 15.607% → e17 18.110% → e22 19.903%。峰值 e22 19.903%，AP50 峰值 e22 33.228%。
- **最近三个不重叠窗口：** e1–e2 均值 1.961%，ΔB/S -0.286 / -0.599 pp；e3–e12 均值 12.378%，ΔB/S +0.049 / -0.701 pp；e13–e22 均值 18.261%，ΔB/S +0.411 / -0.143 pp。
- **判定：** 短程候选。只有 22 轮，近期明显领先 B，先做梯度诊断和有终点的对照。
- **失败原因或未达标风险：** 低重叠时，当前系数 `alpha` 接近 1，插值框被拉到 GT 附近，损失虽可获得交集，但传回真实预测框时要乘 `1-alpha`；原框不相交时仍依赖 L1 等信号。这项梯度是否不足要按重叠区间测量；22 轮实际上在追近 S，当前不属于已确认失败。
- **如何复核：** 用低/零 IoU 的小框例子检查中心与宽高梯度，再在相同预算比较动态系数、固定系数和 GIoU。

### 运行-100

**TSL** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-TSL/results.csv)

- **当前曲线（AP）：** e1 0.211% → e8 8.707% → e15 12.011% → e21 13.747% → e28 15.235%。峰值 e28 15.235%，AP50 峰值 e28 26.575%。
- **最近三个不重叠窗口：** e1–e8 均值 5.686%，ΔB/S -2.748 / -3.494 pp；e9–e18 均值 11.389%，ΔB/S -4.855 / -5.472 pp；e19–e28 均值 14.249%，ΔB/S -5.807 / -6.254 pp。
- **判定：** 建议暂停排查。当前 28 轮明显落后，先拆项再训练。
- **失败原因或未达标风险：** 三个目标同时影响框和层间监督。高斯图强调区域对齐，可能容许多个匹配框共用一片响应；早期末层教师还会放大不稳定预测。两个近段对 S 的差距扩大到约 6.25 pp，未有单项 loss 和梯度证明某一路独占责任。
- **如何复核：** 同一批数据逐个关闭 SD/PGDE/SARD，记录真实步数上的预热系数、每项梯度和目标去重情况。

### 运行-101

**SUAL-B** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SUAL-B/results.csv)

- **当前曲线（AP）：** e1 0.189% → e5 7.363% → e9 11.020% → e14 12.879% → e18 13.984%。峰值 e18 13.984%，AP50 峰值 e18 24.336%。
- **最近三个不重叠窗口：** e1–e8 均值 6.115%，ΔB/S -2.319 / -3.065 pp；e9–e18 均值 12.651%，ΔB/S -3.593 / -4.210 pp。
- **判定：** 建议暂停排查。近期落后 S 约 4.21 pp，先验证权重是否按预期分配。
- **失败原因或未达标风险：** 层间框波动既可代表难例，也可能只是早期解码器在做正常修正；把它作为放大系数可能强化尚不可靠的正样本。18 轮已产生非零 AP，说明它没有重现全量 SUAL 的三轮零 AP，不能用这一条证明原版的其它组件是唯一原因。
- **如何复核：** 用相同权重/种子对照 `sual_rho=0`，记录权重饱和率、层间漂移与匹配质量；不要把 probe 与全量 SUAL 当完全等价。

### 运行-102

**SRMAL** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-SRMAL/results.csv)

- **当前曲线（AP）：** e1 0.118% → e4 4.045% → e7 8.147% → e10 10.341% → e13 11.476%。峰值 e13 11.476%，AP50 峰值 e13 20.061%。
- **最近三个不重叠窗口：** e1–e3 均值 1.402%，ΔB/S -2.242 / -3.070 pp；e4–e13 均值 8.737%，ΔB/S -4.554 / -5.189 pp。
- **判定：** 建议暂停排查。早期明显落后，先拆开两条改动。
- **失败原因或未达标风险：** 指数会压低中等质量分数；匹配端又按另一几何排序重选小框，分类与分配同时发生变化。13 轮的大差距提示先排查分数和正样本，不能用当前曲线分清质量目标、指数或匹配成本哪个导致。
- **如何复核：** 只保留 MAL 且 `tau=0`、加入混合质量但关闭 matcher 对齐、最后开 matcher；比较低分正样本比例和 top-k 召回。

### 运行-103

**DSAW-v6** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-DSAW-v6/results.csv)

- **当前曲线（AP）：** e1 0.323% → e2 4.037% → e3 6.197% → e4 8.864% → e5 9.595%。峰值 e5 9.595%，AP50 峰值 e5 18.422%。
- **最近三个不重叠窗口：** e1–e5 均值 5.803%，ΔB/S -0.112 / -0.941 pp。
- **判定：** 仅有 5 轮。先验证早期匹配，暂不按当前记录作长训决定。
- **失败原因或未达标风险：** 随机初始化早期大多数候选几乎不重叠，低 IoU 门可能大范围开启，衰减因子此时也较大；干预的恰好是最不稳定的匹配阶段。只有 5 轮，不足以确认最终能力或因果。
- **如何复核：** 在同一首轮数据上记录门开启比例及匹配翻转，分别对照全关、从首步开、延迟开。

### 运行-104

**SUAL** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SUAL/results.csv)

- **当前曲线（AP）：** e1 0.000% → e2 0.000% → e3 0.000%。峰值 e1 0.000%，AP50 峰值 e1 0.000%。
- **最近三个不重叠窗口：** e1–e3 均值 0.000%，ΔB/S -3.643 / -4.471 pp。
- **判定：** 建议停训排查。当前失败表现是验证输出无有效精度，未观察到 NaN 证据。
- **失败原因或未达标风险：** **确认异常启动，根因待查。** 三轮 AP50 和 AP 均为 0；训练分类 loss 依次 0.02766、0.00088、0.00475，且已记录的 loss 为有限值。应先排查正样本目标或匹配索引是否正确、分类分支是否塌到背景、各项梯度比例。SUAL-B 未重现零 AP，但实现也改了归一化和适用范围，不能反推单一元凶。
- **如何复核：** 固定首批样本重放，核对匹配和 DN 索引、正/负 logits、质量目标、各损失及梯度范数；逐项开启 SLS、SQCL、UR/UM，先恢复非零验证 AP。

### 运行-105

**Decoder-P3EdgeRefine** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-Decoder-P3EdgeRefine/results.csv)

- **当前曲线（AP）：** e1 1.028% → e75 28.150% → e148 30.872% → e221 31.513% → e295 31.355%。峰值 e244 31.761%，AP50 峰值 e243 51.476%。
- **最近三个不重叠窗口：** e266–e275 均值 31.415%，ΔB/S -0.378 / -0.643 pp；e276–e285 均值 31.408%，ΔB/S -0.266 / -0.467 pp；e286–e295 均值 31.407%，ΔB/S -0.310 / -0.541 pp。
- **判定：** 维持停训结论。多续 7 轮（e288→e295）末轮反而回落 0.088 pp，离峰值已过 51 轮；补到 350 轮的反超依据不足。
- **失败原因或未达标风险：** [e120 同权重诊断](../runs/diagnostics/p3edgerefine_epoch120/report.md)中，79.54% 的 query 框实际被修，但最大边位移的中位数只有 0.122 px；打开修边比关闭仅多 +0.0184 pp AP、+0.0473 pp AP75。修边只能作用于已有候选。同一检查点的第 3 层原回归在探针的 7,200 个 query 上末个 ReLU 输出全零，整套验证图的原框几乎只对第 2 层参考框加常数偏置。这是 e120 的定位瓶颈，尚不清楚何时发生、到 e244/e288 是否仍在，也未证实由修边分支引起。
- **如何复核：** 有后段权重时先复测第 3 层激活、边位移和修边开关的 AP75、小目标 AP；若回归失活可复现，先对照原回归头与 LeakyReLU，再单独加 P3 读出。只有 e120 权重时保留作诊断，不从这里补跑到 e288。
- **复盘更新（2026-11-09）：** e74 时保留短训资格；e91–e100 的 ΔS 均值曾到 −0.077 pp，e111–e120 回到 −0.314 pp。当前 e288 的曲线和 e120 的固定权重诊断支持结束该配置。
- **复盘更新（2026-11-29）：** CSV 增至 e295，末轮 AP 31.355%，后段平台未变；停训结论维持。

### 运行-106

**Decoder-P3EdgeRead-L23** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-P3EdgeRead-L23/results.csv)

- **当前曲线（AP）：** e1 0.653% → e88 28.672% → e175 30.831% → e263 31.267% → e350 31.339%。峰值 e341 31.436%，AP50 峰值 e341 51.112%。
- **最近三个不重叠窗口：** e321–e330 均值 31.264%，ΔB/S -0.403 / -0.532 pp；e331–e340 均值 31.339%，ΔB/S -0.383 / -0.569 pp；e341–e350 均值 31.353%，ΔB/S -0.483 / -0.563 pp。
- **判定：** 收档。已按 11-09 建议续训到 350 轮，峰值 31.436% 出现在 e341 且从未接近 S；不再投入。
- **失败原因或未达标风险：** 末轮小幅高于 B，但近期 AP50 和 AP 均值未超 B。两层读出和激活一起变动，当前没有逐层数据来判断是读出不够准、激活改动还是运行差异。P3 的局部采样依赖已有参考框，不能补回根本未入选的目标；EdgeRefine 的 e120 失活结论不适用于 L23。
- **如何复核：** 固定末层回归头，按只改激活 → 只加第 3 层边缘 → 再加第 2 层上下文逐项比对；保存阶段权重，记录激活、边位移、AP75 和小目标 AP。用固定权重逐个关闭读取分支，确认哪一层实际提供增益。
- **复盘更新（2026-11-29）：** 该运行实际续满 350 轮（11-09 时本地只见 e62）。早期对 B 的小幅领先没有延续：全程峰值 31.436% 低于 B/S 历史峰值，末段对 S 稳定落后约 0.55 pp；两层读出 + LeakyReLU 的组合按当前证据不再推进。

### 运行-107

**Decoder-RGCSAv2** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-Decoder-RGCSAv2/results.csv)

- **当前曲线（AP）：** e1 0.414% → e43 24.768% → e85 28.473% → e126 30.114% → e168 30.503%。峰值 e152 30.756%，AP50 峰值 e152 50.095%。
- **最近三个不重叠窗口：** e139–e148 均值 30.547%，ΔB/S -0.079 / -0.646 pp；e149–e158 均值 30.683%，ΔB/S +0.012 / -0.780 pp；e159–e168 均值 30.625%，ΔB/S -0.247 / -0.854 pp。
- **判定：** 建议停训。延到 168 轮没有维持自身峰值，也未追近 S。
- **失败原因或未达标风险：** 有界打分减少偏置淹没内容的风险，但邻居消息又会把相近目标的内容混到一起；几何相近不等于同一实例。峰值在第 152 轮，之后对 S 的三个窗口差距逐段扩大，无法判断是新增消息路径还是前置几何仍不可靠。
- **如何复核：** 固定一项只开有界偏置，再单独加几何消息；按匹配 GT 是否相同统计邻居特征相似性和重复框。

### 运行-108

**Decoder-RGCSA** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-Decoder-RGCSA/results.csv)

- **当前曲线（AP）：** e1 0.779% → e35 23.566% → e68 27.910% → e101 29.388% → e135 30.213%。峰值 e131 30.303%，AP50 峰值 e126 49.476%。
- **最近三个不重叠窗口：** e106–e115 均值 29.719%，ΔB/S +0.020 / -0.638 pp；e116–e125 均值 30.029%，ΔB/S -0.027 / -0.502 pp；e126–e135 均值 30.228%，ΔB/S +0.034 / -0.622 pp。
- **判定：** 建议暂停。只在能定位偏置问题后再改结构。
- **失败原因或未达标风险：** 当前几何偏置无界；参考框不可靠或尺寸归一化放大中心距时，几何 logits 可能压过内容 logits，使注意力过早偏向某些邻居。135 轮仍低于 S，日志没有偏置幅度，无法仅凭 AP 确认饱和程度。
- **如何复核：** 固定权重按层限制偏置幅度，记录内容/几何 logits 的尺度与分位数，检查同 GT 重复框及重叠异 GT 的注意力。

### 运行-109

**FQRank** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-FQRank/results.csv)

- **当前曲线（AP）：** e1 0.652% → e35 23.079% → e69 27.081% → e102 28.880% → e136 29.934%。峰值 e136 29.934%，AP50 峰值 e135 48.658%。
- **最近三个不重叠窗口：** e107–e116 均值 29.282%，ΔB/S -0.458 / -1.096 pp；e117–e126 均值 29.574%，ΔB/S -0.500 / -0.963 pp；e127–e136 均值 29.823%，ΔB/S -0.392 / -1.066 pp。
- **判定：** 建议停训。136 轮仍没有追近 BlockSparse 的趋势，刷新自身最高轮次不是继续长训的依据。
- **失败原因或未达标风险：** 第 89→136 轮自身 AP 增约 1.681 pp，S 同期也增约 1.666 pp；最近 30 轮逐轮均未超过 B 或 S。质量信号来自已选 query 的后续预测，回传到共享特征和乘法降权可能同时影响弱小目标候选；现有结果分不清排序影响和辅助梯度影响。
- **如何复核：** 同一权重设 `alpha=0` 对照候选召回和 AP，再单独训练‘只做质量监督、不参与选点’与‘监督不回传共享特征’；CGQS 的诊断结果不能代替本实验。

### 运行-110

**CLDM** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-CLDM/results.csv)

- **当前曲线（AP）：** e1 0.371% → e33 23.022% → e65 26.744% → e96 28.739% → e128 29.781%。峰值 e127 29.810%，AP50 峰值 e127 48.565%。
- **最近三个不重叠窗口：** e99–e108 均值 29.030%，ΔB/S -0.360 / -1.160 pp；e109–e118 均值 29.295%，ΔB/S -0.513 / -1.135 pp；e119–e128 均值 29.656%，ΔB/S -0.437 / -0.922 pp。
- **判定：** 建议暂停。先确认写入目标的质量和额外归一化的作用。
- **失败原因或未达标风险：** 置信阈值倾向保留容易识别的目标，也可能留住高分误框或重复框，被遮挡且低分的对象反而没进缓存。当前读出在有缓存时额外经过 LN，`alpha=0` 也未必等于跳过整条路径。128 轮差距有所收窄，仍明显落后。
- **如何复核：** 在相同权重上比较完整旁路、只关 `alpha` 与原设置；统计写入 query 的 GT 匹配率、重复率和被遮挡目标覆盖。

### 运行-111

**Decoder-P2Proposal32** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-P2Proposal32/results.csv)

- **当前曲线（AP）：** e1 0.343% → e27 21.335% → e53 26.151% → e79 28.228% → e105 29.150%。峰值 e103 29.156%，AP50 峰值 e105 47.506%。
- **最近三个不重叠窗口：** e76–e85 均值 28.301%，ΔB/S +0.071 / -0.485 pp；e86–e95 均值 28.671%，ΔB/S -0.021 / -0.656 pp；e96–e105 均值 29.070%，ΔB/S -0.137 / -0.970 pp。
- **历史状态：** 保存至 e105。末窗低于 B/S，缺长训、逐阶段专项复评和实际中止原因。

### 运行-112

**NSQ** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-NSQ/results.csv)

- **当前曲线（AP）：** e1 0.275% → e24 19.574% → e47 25.031% → e71 27.731% → e94 28.955%。峰值 e94 28.955%，AP50 峰值 e94 47.566%。
- **最近三个不重叠窗口：** e65–e74 均值 27.554%，ΔB/S +0.018 / -0.547 pp；e75–e84 均值 28.268%，ΔB/S +0.102 / -0.466 pp；e85–e94 均值 28.727%，ΔB/S +0.064 / -0.552 pp。
- **判定：** 暂不长训。近期略优于 B，离 S 仍有约 0.55 pp。
- **失败原因或未达标风险：** 初期参考框噪声会让 IoU 竞争者排序不稳；Morton 邻域只能近似空间相邻，区域摘要也会合并重叠不同实例。三个分支同时更换，94 轮的差距不能定位到某一路。
- **如何复核：** 先统计真实重复 query 进入 top-n 的召回，然后固定另外两路逐个关闭选择、区域和局部支路。

### 运行-113

**CGQS** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-CGQS/results.csv)

- **当前曲线（AP）：** e1 0.363% → e20 17.775% → e39 22.694% → e58 25.910% → e77 27.391%。峰值 e76 27.408%，AP50 峰值 e76 45.548%。
- **最近三个不重叠窗口：** e48–e57 均值 25.124%，ΔB/S -0.657 / -1.214 pp；e58–e67 均值 26.286%，ΔB/S -0.616 / -1.127 pp；e68–e77 均值 27.168%，ΔB/S -0.573 / -1.155 pp。
- **判定：** 建议停训当前乘法排序。第 77 轮已有同一检查点的直接证据。
- **失败原因或未达标风险：** **固定权重诊断已证实排序副作用。** [第 77 轮诊断](../runs/diagnostics/cgqs_epoch77/report.md) 中，只把排序换回 `p_cls`，复测 mAP50–95 从 27.3904% 到 27.7907%（+0.4003 pp），小目标 top-300 在 IoU=0.50 的召回从约 79.5643% 到 80.6791%。这证明该权重下乘中心度有害，未证明中心度辅助监督本身有害，也未解释全部差距。
- **如何复核：** 若复做，固定原排名只保留中心度辅助监督，再单独比较弱中心度排序；诊断优先于直接续跑。

### 运行-114

**QuerySupplementDecode** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-QuerySupplementDecode/results.csv)

- **当前曲线（AP）：** e1 0.599% → e17 17.009% → e33 22.239% → e50 24.955% → e66 26.646%。峰值 e66 26.646%，AP50 峰值 e66 44.671%。
- **最近三个不重叠窗口：** e37–e46 均值 23.708%，ΔB/S -0.403 / -1.237 pp；e47–e56 均值 25.158%，ΔB/S -0.501 / -1.072 pp；e57–e66 均值 26.217%，ΔB/S -0.583 / -1.087 pp。
- **判定：** 建议停训排查。当前 AP50 接近 B，但 AP 对 B 的缺口仍约 0.6 pp，对 S 仍约 1.1 pp，继续原样长训的依据不足。
- **失败原因或未达标风险：** [冒烟验证](../runs/diagnostics/fsv7_query_supplement/verify_isolated.json)确认当前实现能产生排序及额外解码损失，不能代表正式 run 的触发率和收益。训练用 GT 选补位，推理只有候选真的排入 top-300 且最终框/分数改善才获益。较宽松 IoU 下的 AP50 与总 AP 分化提示应检查高 IoU 定位和排序；日志没有 AP75 与进位率。启动前已有差距，不能把全部落后归因于补位分支。
- **如何复核：** 从同一 e30 检查点分叉，比较原生、只开 rank、rank + decode；记录候选真实进入 top-300 的比例、被挤出 query 的覆盖损失及 AP75/小目标 AP，再决定是否重训。

### 运行-115

**Decoder-FSGSA** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-Decoder-FSGSA/results.csv)

- **当前曲线（AP）：** e1 0.241% → e14 17.012% → e27 21.502% → e41 24.383% → e54 25.983%。峰值 e54 25.983%，AP50 峰值 e54 42.634%。
- **最近三个不重叠窗口：** e25–e34 均值 22.126%，ΔB/S +0.307 / -0.245 pp；e35–e44 均值 24.110%，ΔB/S +0.298 / -0.501 pp；e45–e54 均值 25.471%，ΔB/S +0.087 / -0.547 pp。
- **判定：** 有阶段性信号。尚未追平 S，完成同轮消融后再考虑延长。
- **失败原因或未达标风险：** 当前前向仍把跨 query 的内容作为残差注入，只是改它的幅度；因此若问题是重复 query 互相拉近，门可能放大已混合的内容，无法实现单独调制 query 自身。最近三个窗口对 S 的差距扩大。
- **如何复核：** 同一权重设 `gamma=0`，对比门打开前后的 query 相似度；如改成只调制本 query，另立独立变体。

### 运行-116

**Decoder-PCSSA** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-PCSSA/results.csv)

- **当前曲线（AP）：** e1 0.345% → e9 14.090% → e17 17.803% → e25 20.356% → e33 22.365%。峰值 e33 22.365%，AP50 峰值 e33 37.486%。
- **最近三个不重叠窗口：** e4–e13 均值 13.291%，ΔB/S -0.000 / -0.634 pp；e14–e23 均值 18.279%，ΔB/S +0.036 / -0.493 pp；e24–e33 均值 21.278%，ΔB/S -0.272 / -0.805 pp。
- **判定：** 暂缓续训。早期落后明显，先验证结构假设；现有轮数不足以判断最终上限。
- **失败原因或未达标风险：** 每层单个温度只能把竞争整体变软或变硬，不能区分重叠的不同 GT 与重复 query；代码也未约束温度沿深度单调。若 Q 投影偏置非零，缩放投影前的输入也不等于对全部 logits 作纯温度缩放。
- **如何复核：** 记录三层 `1+delta`、投影偏置和同/异 GT 查询对的熵，固定权重以 `delta=0` 复查；再考虑对投影后 logits 的精确缩放。

### 运行-117

**Decoder-CIR** · [完整 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-CIR/results.csv)

- **当前曲线（AP）：** e1 0.631% → e9 14.599% → e16 17.412% → e23 20.021% → e31 22.221%。峰值 e31 22.221%，AP50 峰值 e31 37.281%。
- **最近三个不重叠窗口：** e2–e11 均值 11.481%，ΔB/S +0.299 / -0.405 pp；e12–e21 均值 17.705%，ΔB/S +0.242 / -0.335 pp；e22–e31 均值 21.061%，ΔB/S +0.069 / -0.429 pp。
- **判定：** 保留阶段复查。已有 31 轮，不能据此判断长训能超过 S。
- **失败原因或未达标风险：** 它只能重分配已有采样点周围的四邻权重；采样点若已偏离目标，无法靠插值跳到正确区域。当前 31 轮刚到配置的渐增末段附近，日志仍领先 B 的近期均值，尚无证据判为结构失败。
- **如何复核：** 有原检查点时可先到 50–60 轮；对照 `cir_strength=0` 的固定权重复测，并观察最近 10 轮对 S 的差距是否缩小和 AP75 是否改善。

### 运行-118

**AGGQA** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-AGGQA/results.csv)

- **当前曲线（AP）：** e1 0.354% → e7 12.478% → e12 14.991% → e17 16.888% → e23 19.344%。峰值 e23 19.344%，AP50 峰值 e23 33.494%。
- **最近三个不重叠窗口：** e1–e3 均值 3.766%，ΔB/S +0.122 / -0.706 pp；e4–e13 均值 12.849%，ΔB/S -0.442 / -1.076 pp；e14–e23 均值 17.565%，ΔB/S -0.678 / -1.207 pp。
- **判定：** 暂缓续训。早期落后明显，先验证结构假设；现有轮数不足以判断最终上限。
- **失败原因或未达标风险：** 同一个物体的重复 query 若落在网格两侧，彼此没有直接竞争；拥挤组的均值代表也可能抹平对象区别。23 轮尚不能排除随参考框变准而改善，当前没有跨格重复率可证实。
- **如何复核：** 用 GT 分组统计同物体 query 跨格比例；只改网格原点或加入邻格直接交互，比较去重和召回。

### 运行-119

**SGM** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-SGM/results.csv)

- **当前曲线（AP）：** e1 0.071% → e8 9.723% → e15 13.437% → e22 15.737% → e29 18.006%。峰值 e29 18.006%，AP50 峰值 e29 32.147%。
- **最近三个不重叠窗口：** e1–e9 均值 5.772%，ΔB/S -3.304 / -4.030 pp；e10–e19 均值 13.186%，ΔB/S -3.491 / -4.089 pp；e20–e29 均值 16.611%，ΔB/S -3.770 / -4.234 pp。
- **判定：** 建议暂停排查。当前是显著早期劣势，尚未确认发生数值发散。
- **失败原因或未达标风险：** 与记忆预测不同的纹理不一定是目标，罕见背景也会获得较大写入权重；共享记忆槽及按距离取近邻可能引入错误上下文。到第 29 轮对 S 的两个十轮窗口均落后约 4 pp，现有日志不足以判定门开启、数据配置或其它训练差异的贡献。
- **如何复核：** 先核对训练参数、首轮是否等价和 `out_gate` 轨迹；冻结权重只关记忆/近邻增量，对照原可变形路径后再决定重训。

### 运行-120

**QGA** · [完整 CSV](../runs/train/rtdetr_r18_DSAWACGAv5-P2SPDOKMFSV7-QGA/results.csv)

- **当前曲线（AP）：** e1 0.262% → e4 8.440% → e7 12.659% → e10 14.754% → e13 15.857%。峰值 e13 15.857%，AP50 峰值 e13 28.185%。
- **最近三个不重叠窗口：** e1–e3 均值 3.850%，ΔB/S +0.207 / -0.621 pp；e4–e13 均值 13.168%，ΔB/S -0.123 / -0.757 pp。
- **判定：** 仅有早期记录。先核对机制是否生效；当前证据不足以判断长训，暂不直接增加完整预算。
- **失败原因或未达标风险：** 高 IoU 预测框既可能是重复框，也可能来自拥挤画面中的两个真实对象，早期参考框还未稳定。无标签的相似性惩罚可能压低第二类对象；仅 13 轮无法确认。
- **如何复核：** 用 Hungarian 匹配把被惩罚 query 对拆成同 GT、异 GT 和未匹配，统计各自占比；分别试关闭、延迟开启或只惩罚同 GT 重复对。

### LateMarginalCoverage 失败复盘

2026-12-01 补录。依据本地 e1–e207 训练记录及基础版 B 的固定权重诊断。本地仅有 CSV，训练参数、检查点、AP75 和新增损失分项均缺少直接记录。

- **改动。** 推理网络沿用 B 的 DSAWACGAv5 骨干、FSV7 特征融合和 300 query × 3 层解码器。训练端同时加入末层边缘、encoder 边缘与候选提分三项，配置权重分别为 1.0、0.50、0.65。总调度系数在 e1–e120 为零，e121 开始平滑上升，e215 达到 1。 [模型与损失配置](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-LateMarginalCoverage.yaml)
- **训练证据。** e101–e120 平均 AP 已领先 B **0.682 pp**。e176 达到峰值 AP **31.515%**、AP50 **50.867%**。e207 按配置已达到约 **98.0%** 的调度系数，当轮 AP/AP50 为 **31.436% / 50.841%**。e198–e207 AP 均值为 **31.435%**，同轮 ΔB/S 为 **+0.059 / −0.355 pp**。e207 验证 GIoU 和 L1 分别为 0.61436、0.06143，B 同轮为 0.60946、0.06029。开启前已有领先，接近满权重时优势收窄，现有记录无法确认新增损失带来了定位收益。 [LateMarginalCoverage CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-LateMarginalCoverage/results.csv) · [B CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7/results.csv)
- **边缘监督的局限。** 末层和 encoder 边缘项只处理原 Hungarian 匹配后的框，当前 IoU≤0.40 时权重为零。对短边低于 8 px 的目标再乘 `(短边/8)²`。在 B 的 e265 验证缓存中，该短边组小目标的乘子平均为 **0.404**，该组 D3 几何 R75 仅 **31.465%**。权重设计偏向已有较好重叠且尺寸稍大的小框，给极小框和低重叠框的直接修正信号有限。 [边缘损失实现](../ultralytics/utils/loss_plugins/late_marginal_coverage_loss.py#L123) · [基础版分组覆盖](reference/RTDETR_VisDrone_四组权重分阶段诊断.md)
- **候选监督的局限。** 该项从 Top-300 外按分数取至多 512 个候选，每图最多提分 12 个，还要求候选几何质量达标并可安全替换原有候选。候选框坐标用停止梯度的特征在无梯度模式下生成，额外监督直接施加在候选的目标类别分数上。用 B 的 e265 缓存做宽松估算，以全池最大 IoU 判断可改善的 GT、略去候选归属门槛，对每图取该 GT 数与安全尾部名额的较小值并累加，得到 **560 个潜在晋升名额，相当于 38,759 个 GT 的 1.44%**。该估算反映基础版权重下的筛选范围，LateMarginalCoverage 自身的实际触发率仍需分项日志。 [候选损失实现](../ultralytics/utils/loss_plugins/late_marginal_coverage_loss.py#L158) · [B 预测缓存](../runs/diagnostics/rtdetr_core_20261130/combined.npz)
- **停续训与复验。** 建议结束当前三项全开的配置。若复验边缘机制，从同一份后期 B 权重分叉，配对比较原损失和仅启用 `final_edge_gain`，将 `encoder_edge_gain` 与 `reserve_gain` 设为零。记录分项损失以及跨过和跌破 IoU 0.75 的框数，主看 AP75 和短边 8–16 px 小框的同类 R75，并同时观察短边 <8 px 组的覆盖。 [阶段诊断中的复验方案](reference/RTDETR_VisDrone_四组权重分阶段诊断.md#L442)
