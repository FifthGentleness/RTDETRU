# V7 末层类别间隔损失

本实验用倒数第二个解码层（D2）的正确类别边距，监督最后一层（D3）中同槽、同一标注的类别判别。线上仍取 D3 的框和类别分数。主指标是 VisDrone 的 mAP50–95，下文记 AP，表内精度均为百分数，差值单位为百分点。

## 选择依据

V7 的同一份 e265 best 权重在 548 张 val 图（38,759 GT）上，以 640×640 拉伸、FP32、RGB/255、每图全部 300 个输出、无 NMS 或置信度截断复评。原生 D3 得到 AP/AP50/AP75 **31.943/51.459/33.051**。

| 固定 D3 框的回放 | AP | AP50 | AP75 |
|---|---:|---:|---:|
| D3 类别与对应概率 | 31.943 | 51.459 | 33.051 |
| D2 类别，取 D3 对该类的概率 | 32.192 | 51.643 | 33.338 |
| D3 类别，取 D2 对该类的概率 | 32.030 | 51.597 | 33.200 |
| D2 类别与对应概率 | 32.262 | 51.709 | 33.510 |

类别判定和类内置信度排序都值得关注。前者在这份权重上的单独回放增量更大。e350 的 D2 和 D3 整层 AP 分别为 32.031、31.906，AP75 为 33.143、32.926。这个末轮比较同时包含框和分类差异。e265 原生 D3 匹配中，D2 对而 D3 错有 623 对，反向有 634 对。直接复制 D2 也会抹掉 D3 的正确修正。[阶段诊断与固定框回放](reference/RTDETR_VisDrone_四组权重分阶段诊断.md) · [e350 逐层结果](../runs/diagnostics/rtdetr_core_20261130/combined_last.json)

定位与候选覆盖也限制上限。小目标按 640 输入上的 $\sqrt{wh}<32$ 像素划分，全候选几何 R75 为 53.197%，Top-300 为 48.386%，D3 为 50.757%。全部 GT 中有 16,938 个在 D3 找不到 IoU≥0.75 的框，另有 2,254 个有几何候选却缺少同类候选。对 5,803 个同类、IoU 在 [0.60,0.85)、短边 8–16 px 的小框，借助 GT 每条边最多修正 0.5 px，1,735 个框跨过 0.75，整体 AP75 提高 3.102 个百分点。这是已有候选的定位余量。固定 TP 匹配后用真值做理想排序，AP75 可达 44.649%，量化的是另一种余量。新增项只直接影响已有匹配槽位的类别判别；几何缺口仍限制极小目标收益。[固定权重诊断](reference/RTDETR_VisDrone_四组权重分阶段诊断.md) · [边界修正回放](../runs/diagnostics/fsv7_weight_audit_20261118/report.md)

### 历史损失的早期优势能保留多久

基线从 YAML 随机初始化，pretrained=False、resume 为空、seed 0、640、batch 4、FP32，AdamW 的学习率和权重衰减均为 0.0001，350 轮。项目 CSV 逐轮记录 AP、AP50；AP75、逐类和小目标指标来自指定权重的专项复评。以下窗口按共同轮次逐轮相减后取平均。历史变体中多组只有 CSV，同轮比较无法控制其启动权重、种子及历史代码差异。[基线参数](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7/args.yaml) · [历史逐轮日志索引及续训勘误](FSV7_训练成绩与阶段诊断.md)

| 历史损失 | ΔAP e161–180 | ΔAP e181–200 | ΔAP e201–220 | 本次运行峰值 | 末轮 | 末 10 轮 ΔAP |
|---|---:|---:|---:|---:|---:|---:|
| DSAW-CandidateFocus | +0.534 | +0.506 | +0.455 | 31.938 @208 | 299 | 约 0.000 |
| MGIoU-HBB-IoUScale | +0.395 | +0.241 | +0.220 | 31.879 @281 | 322 | −0.035 |
| SQA | +0.022 | −0.061 | −0.059 | 31.741 @289 | 295 | −0.081 |
| NeighborOverlap | +0.061 | −0.077 | −0.377 | 31.662 @308 | 350 | −0.335 |
| DSAW-v4 | +0.242 | +0.022 | +0.001 | 32.046 @309 | 343¹ | +0.119 |

¹ v4 外部 CSV 到 e315，末 10 轮 +0.334；检查点历史延伸到 e343，末轮 31.802，与 B 同轮差 −0.002。v4 同时改变回归度量、分类及 L1 权重，峰值领先 B 0.103。IoUOnly 同时关掉分类与 L1 调制，到 e261 峰值 31.449 @238，单项贡献无法据此拆开。Edge 从 v4 分叉，可归属的 e310–350 共 41 行，峰值 32.020 @310，e350 为 31.854，比 B 低 0.052。LateMarginalCoverage 在新增损失生效前的 e101–120 已领先 0.682，e198–207 收窄到 0.059。以上结果支持用后期窗口和末轮独立验收。[v4 检查点历史](../runs/diagnostics/fsv7_dsaw_iouonly_20261118/full_v4_checkpoint_history.json) · [历史结果及各损失说明](FSV7_训练成绩与阶段诊断.md)

| B 的后期记录 | e200 | e225 | e250 | e265 | e275 | e300 | e325 | e350 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AP | 31.374 | 31.326 | 31.708 | **31.943** | 31.677 | 31.763 | 31.711 | **31.906** |

B 在 e200–249、250–299、300–349、331–350 的 AP 均值依次为 31.433、31.733、31.690、31.779。e265/e350 的 AP50 分别为 51.459/51.367，AP75 为 33.051/32.926。小目标 e265 的分组 AP/AP50/AP75 为 27.780/47.996/28.073，短边 <8 px 的 AP75 为 13.099。小目标几何 R75 在这两个权重上分别为 50.757/50.901，同类 R75 为 45.243/45.279。分组 AP 按输入尺度并冻结全体匹配，区别于 COCO 原图尺度的 AP_S。[完整逐轮 CSV](../runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7/results.csv) · [尺寸分组协议](reference/RTDETR_VisDrone_四组权重分阶段诊断.md)

| B 的逐类 AP | pedestrian | people | bicycle | car | van | truck | tricycle | awning-tricycle | bus | motor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| e265 | 30.096 | 23.008 | 12.697 | 63.748 | 38.855 | 28.883 | 24.554 | 12.777 | 52.431 | 32.381 |
| e350 | 30.431 | 23.086 | 13.437 | 63.494 | 38.775 | 28.683 | 23.717 | 11.082 | 54.038 | 32.315 |

## 实际生效的原损失

`train.py --model` → `RTDETR.train` → `RTDETRTrainer.get_model` → `RTDETRDetectionModel.loss/init_criterion`。原 YAML 没有 loss_name，选择 RTDETRDetectionLoss(use_vfl=True)。V7 的骨干含 DSAWACGAv5，基线训练仍用原生损失。新 YAML 通过现有 build_loss 注册表选择插件。[模型损失入口](../ultralytics/nn/tasks.py) · [原生 DETR 损失](../ultralytics/models/utils/loss.py) · [VFL 与 Focal 定义](../ultralytics/utils/loss.py)

设每层匹配集合为 $\mathcal M$，配对数 $M=|\mathcal M|$，$N=\max(M,1)$。框为归一化 $(c_x,c_y,w,h)$。令 $a_{ic}$ 为匹配类别的 0/1 指示，$q_i$ 为匹配框对 GT 的普通 IoU，预测框停止梯度；未匹配位置取零。$p_{ic}=\sigma(z_{ic})$。有匹配时该层损失为

$$
L_{cls}=\frac{1}{N}\sum_{ic}[a_{ic}q_i+(1-a_{ic})0.75p_{ic}^2] \,\mathrm{BCEWithLogits}(z_{ic},a_{ic}q_i),
$$

$$
L_{layer}=L_{cls}+\frac{5}{N}\sum_{i\in\mathcal M}\|b_i-g_i\|_1+\frac{2}{N}\sum_{i\in\mathcal M}(1-\mathrm{GIoU}(b_i,g_i)).
$$

负类的 $p^2$ 参与求导。分类实现先沿 query 维取均值，再乘 $Q/N$，等价于上式。分母按本进程该层的实际配对数计算，含空图的批次仍在全部 query 上进行分类。整批无 GT 时分类回退全负 Focal（α=0.25、γ=1.5），回归两项为零。

| 预测分支 | 原生指派与监督 | 新增项 |
|---|---|---|
| 常规 D3 | 逐图 Hungarian，VFL、L1、GIoU | 只对 D3 匹配槽位的分类 logits 计算一次 |
| Encoder Top-300、D1、D2 | 三层分别匹配，各算三项，同类项求和为 aux | D2 提供停梯度教师信息 |
| 去噪 D1、D2、D3 | 按 dn_pos_idx 和重复 GT 配对，各层同三项，分母含重复正例，前两层求和为 aux_dn | 无 |
| 验证短栈（encoder + D3） | 沿用项目验证路径 | 无教师，跳过新增项 |

匹配器用无梯度的 focal 正代价减负代价（α=0.25、γ=2）、归一化框 L1 和 $1-\mathrm{GIoU}$，权重 **2/5/2**。新插件先调用一次原 matcher 得到 D3 指派，通过可选参数仅供 D3 原损失复用；encoder/D1/D2 各自继续匹配，DN 使用显式配对。IoU 工具在损失与匹配中共用，函数本身未改动。训练总和包含独立的 loss_class_margin；项目 CSV 的三个损失列只记录原 D3 三项。无 DN 元数据时原六个 DN 键为零。[匹配代价实现](../ultralytics/models/utils/ops.py) · [原基线配置](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml)

## 新增的类别间隔监督

对每个 D3 匹配槽和其标注类别 $y$，沿同一槽读 D2、D3 现有分类 logits。两层分别选自己的最高错误类。令 $m_k=z_{k,y}-\max_{c\ne y}z_{k,c}$，$q_k=\mathrm{IoU}(b_k,g)$。D2 框直接与 D3 所配 GT 比较；同槽即可读取，不额外要求 D2 自己的匈牙利指派相同。令

$$
d_i=[\min(2,m_{2i})-m_{3i}]_+,\quad
w_i=\operatorname{stopgrad}\{q_{3i}\,\mathbf{1}[q_{2i}\ge0.5,\ m_{2i}>0]\}.
$$

$$
L_{new}=L_{V7}+\frac{0.25}{N}\sum_{i\in\mathcal M} w_i H(d_i),\qquad
H(d)=\begin{cases}d^2/2 & 0\le d<1\\ d-1/2 & d\ge1.\end{cases}
$$

$m_2$ 也停止梯度。教师必须判对类别且框达到宽松检测门槛 0.5；严格大于零的间隔排除并列第一。上限 2 logit 对应真类与最强竞争类各自 sigmoid 概率的赔率比约 7.4，防止追逐教师的极端置信度。单位 Huber 转折让小缺口平滑衰减。系数 0.25 将新增项作用于单个 logit 的梯度幅值限制到 $0.25q_3/N$。这些是单次设计的默认值，未经参数扫描。已达目标的 D3 不受惩罚。直接梯度只经 D3 真类和其最强竞争类的 logits 回到共享特征，两侧框和 D2 教师均停止梯度。所有匹配行参与分母，新增项不按活跃行数、小目标数或面积重新归一。[Python 实现](../ultralytics/utils/loss_plugins/decoder_class_margin_loss.py) · [训练配置](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DecoderClassMargin.yaml)

这个相对间隔对同一 query 所有 logits 的共同平移不敏感，VFL 继续约束绝对置信度。历史 TCR 做同类跨 query 的排序，CrossLayerBoxDistill 转移框边，TriScale 的可选分类蒸馏由深层向浅层传递。本方案取相反层向的可信类别信息，只在末层间隔不足时产生梯度。它可能帮助已有高 IoU 框恢复正确类别，故 AP75 与易混淆类别是首要观察点。若教师误认相邻同类实例，或真类分数抬升影响类内排序，AP50 或部分稀有类别可能受损。非常小、难以获得可靠 D2 框的目标进入教师门槛较少。[TCR](../ultralytics/utils/loss_plugins/dsaw_v8_tcr_loss.py) · [跨层框蒸馏](../ultralytics/utils/loss_plugins/cross_layer_box_distill_loss.py) · [TriScale](../ultralytics/utils/loss_plugins/tri_scale_loss.py)

### 原始论文与借鉴边界

- Yitong Xing 等，*Enhanced Knowledge Distillation for Detection Transformer via Teacher Prediction Refinement*，2026，arXiv 预印本 2609.19964。其 PPC 模块利用较早层中更可靠的正预测修正蒸馏目标。这里以同一模型的相邻两层代替外部检测教师，仅传递标注支持的类别间隔，边界框只作为可靠性证据。[论文](https://arxiv.org/abs/2609.19964) · [作者代码](https://github.com/xingyitong1/TPRD)
- Wujie Sun 等，*Knowledge Distillation with Refined Logits*，ICCV 2025，1110–1119。该文在分类任务中用标注筛选或修正教师信息，缓解错误教师与监督目标冲突。这里借用按 GT 判断教师可靠性的原则，具体实现改成 DETR 同槽的 IoU 门槛与单侧间隔，未移植其分布损失。[论文](https://openaccess.thecvf.com/content/ICCV2025/html/Sun_Knowledge_Distillation_with_Refined_Logits_ICCV_2025_paper.html) · [作者代码](https://github.com/zju-SWJ/RLD)
- Fangyi Chen 等，*Enhanced Training of Query-Based Object Detection via Selective Query Recollection*，CVPR 2023，23756–23765。论文直接观察到中间解码层的正确检测在后层消失。原法重投选定的中间 query；这里以 V7 自身固定框回放确定监督方向，复用已有 logits，保留原 query 路径。[论文](https://openaccess.thecvf.com/content/CVPR2023/html/Chen_Enhanced_Training_of_Query-Based_Object_Detection_via_Selective_Query_Recollection_CVPR_2023_paper.html) · [作者代码](https://github.com/Fangyi-Chen/SQR)

## 复现与验证

在仓库根目录使用项目 RTDETR 环境（此机为 D:/Anaconda/envs/RTDETR/python.exe，Python 3.8.20、PyTorch 2.0.1+cu118）。完整 350 轮与基线一样从模型 YAML 启动：

```powershell
python train.py --model ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DecoderClassMargin.yaml --name rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DecoderClassMargin --device 0
```

```powershell
python -m tools.check_decoder_class_margin
python tools/replay_decoder_class_margin.py runs/diagnostics/rtdetr_core_20261130/combined.npz
python tools/profile_decoder_class_margin.py
```

合成对照覆盖三图（含一张空图）、六个匹配目标、两组 DN，且刻意让 D2/D3 对同一 GT 选不同槽位。CPU FP32、CPU BF16 autocast 及 CUDA FP16 autocast 均通过（混合精度测试使用低精度 logits、FP32 框与 GT）。两配置四次原生指派、十二项原损失逐项完全相等，新增项手算与实现均为 0.04687470。新增梯度仅在预期的四个 D3 类别 logits 非零，总损失反向有限。还检查了全空、极小框、错误教师、低/零 IoU、学生间隔已足、零权重回退和验证短栈。[可复现检查](../tools/check_decoder_class_margin.py)

同权重、640×640、单张 82 GT 真实训练图上，推理输出 [1,300,14] 逐元素相同。两模型均为 17,612,100 参数、75.25 GFLOPs（项目 THOP 估数）。在 RTX 3050 Laptop 上，FP32、batch 1、e265 相同权重，分别一次热身、六次 GPU 同步计时，含前向、反传和 AdamW 更新。基线/新损失中位数 392.82/405.52 ms，峰值已分配显存 1667.43/1664.64 MiB。耗时差约 +3.2%，短测中几 MiB 的差值不足以判定显存改善。真实额外项 0.00033286，对 D3 分类头权重的梯度范数 0.01742515。原基线使用同预算所需的 640、batch 4、FP32，在本机已于分配峰值 3538.24 MiB 时报 CUDA OOM。此次不能给出新损失的 200–350 轮曲线、后期峰值或第 350 轮精度。[训练步基准](../tools/profile_decoder_class_margin.py)

### 后期固定权重的新增信号

对 e265 best 的原缓存与 e350 last 本次用 CPU、FP32 重新生成的完整 val 输出，把缓存 sigmoid 概率还原为 logits，逐图重算 D3 原生匹配；新增项与独立公式逐图一致。部分图 GT 多于 300，38,759 个 GT 对应 38,725 个 D3 匹配对。活跃定义为该行对新增损失的贡献严格大于零。

| 基线权重 | 教师合格 | 活跃 / 全部匹配 | 活跃且 D3 IoU≥0.75 | 活跃且为小目标 | 每匹配平均贡献（含 0.25） |
|---|---:|---:|---:|---:|---:|
| e265 best | 28,996 | 5,625 / 38,725（14.53%） | 2,445 | 5,263 | 0.002137 |
| e350 last | 29,052 | 5,095 / 38,725（13.16%） | 2,212 | 4,764 | 0.002574 |

D3 IoU≥0.75 的匹配贡献了 e265 和 e350 额外损失总量的 65.0% 和 66.8%。小目标中的短边 <8、8–<16、≥16 px 三组，e265 活跃数为 2,770/1,817/676，e350 为 2,536/1,656/572。损失函数不读取目标尺寸；分布来自原始样本数量、教师可靠性与 D3 的 IoU 权重。若按单图先归一再平均，两份权重的额外项分别为 0.002362、0.002759。这证明在原基线的末轮仍能找到需监督的槽位，训练后该分布和最终 AP 如何变化需要独立检验。[回放程序](../tools/replay_decoder_class_margin.py)

```powershell
python runs/diagnostics/rtdetr_core_20261130/diagnose.py --models combined --checkpoint last --device cpu --cache --output runs/diagnostics/decoder_class_margin_paired/frozen_e350
python tools/replay_decoder_class_margin.py runs/diagnostics/decoder_class_margin_paired/frozen_e350/combined_last.npz
```

### 从 e265 同一权重分叉的 48 步实验

将 B 的 best.pt 分别加载到原配置和新配置。按文件名排序后用固定随机种子 0 从 6,471 张训练图抽 48 张，两个分支沿用同一子集、种子和原训练增强；FP32、640、batch 1、workers 0，各训练一个子集 epoch，使用新建 AdamW、学习率 0.0001、weight decay 0.0001、无 warmup。每组用原生 Trainer 完成反传、权重更新、验证、保存和重载。下表取保存后的 EMA 权重在完整 548 图验证集的原生复评值。

| 初始或短训权重 | AP | AP50 | AP75 |
|---|---:|---:|---:|
| 初始 e265（历史固定权重复评） | 31.943 | 51.459 | 33.051 |
| 原损失，48 步后 | 30.343 | 49.617 | 31.238 |
| 新损失，48 步后 | 30.645 | 49.999 | 31.434 |
| 新减原（按未舍入值） | **+0.302** | **+0.381** | **+0.197** |

| 48 步逐类 AP | pedestrian | people | bicycle | car | van | truck | tricycle | awning-tricycle | bus | motor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 原损失 | 28.651 | 21.198 | 11.955 | 62.199 | 34.802 | 27.839 | 23.503 | 12.024 | 50.741 | 30.516 |
| 新损失 | 28.923 | 21.555 | 11.860 | 62.372 | 35.408 | 28.048 | 23.524 | 13.233 | 50.904 | 30.622 |

两组 AP 均低于初始 e265。单个小子集、batch 1 和重置的优化器使实验只能解释为这 48 步内的配对差。九类 AP 数值上升，awning-tricycle 的 +1.210 最大；bicycle 为 −0.095。没有多种子误差估计。现有硬件未完成新配置从头训练 350 轮，后期峰值能否超过 B 的 31.943%、末轮能否超过 31.906%，均待同预算训练确认。[配对实验脚本](../tools/probe_decoder_class_margin.py) · [原损失结果](../runs/diagnostics/decoder_class_margin_paired/baseline/metrics.json) · [新损失结果](../runs/diagnostics/decoder_class_margin_paired/margin/metrics.json)

分尺寸另用仓库历史诊断脚本对这两份权重逐图前向，FP32、batch 1、548 图，复用全体 GT 的匹配规则。该路径的整体 AP/AP50/AP75 差为 +0.312/+0.428/+0.189，数值与上表原生 Trainer 的批量验证略有差异。同一复评口径下，小目标（33,280 GT）结果如下。

| 短训权重 | 小目标 AP | 小目标 AP50 | 小目标 AP75 |
|---|---:|---:|---:|
| 原损失 | 26.216 | 46.081 | 26.436 |
| 新损失 | 26.451 | 46.504 | 26.562 |
| 新减原 | **+0.235** | **+0.423** | **+0.127** |

短边 <8、8–<16、≥16 px 的小目标 AP75 差依次为 +0.804、+0.285、−0.550。中目标 AP +0.456，大目标组（130 GT）AP −1.673。分尺寸复核命令为 `python runs/diagnostics/decoder_class_margin_paired/evaluate_size.py`。[逐尺寸复评及两条整体评估路径](../runs/diagnostics/decoder_class_margin_paired/size_eval/summary.json)

```powershell
python tools/probe_decoder_class_margin.py baseline runs/diagnostics/decoder_class_margin_paired/baseline
python tools/probe_decoder_class_margin.py margin runs/diagnostics/decoder_class_margin_paired/margin
```
