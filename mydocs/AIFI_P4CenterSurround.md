# FSV7 的 P4 中心与环带差分 AIFI

主方案在 L10 保留基线 P5 全局注意力，让每个 P5 查询读取对应 P4 小格及其周围一圈，将两组读数的差送入原 FFN。目的是给粗尺度语义增加局部对比证据，优先检验 VisDrone mAP50–95、AP75 和小目标定位。已完成整模前向、检测损失反向和复杂度验证，检测精度尚待配对训练。

## 影响选择的历史结果

| 历史模型 | 记录 | 对本次选择的影响 |
| --- | --- | --- |
| B 与 BlockSparse V1（S） | 同为 350 轮，日志 mAP50–95 峰值 31.943% 与 32.189%（+0.246 pp），末 20 轮均值 31.779% 与 31.912%。同协议 best 复评 AP50 为 51.459% 与 51.683%，AP75 为 33.051% 与 33.548%。 | S 是必须复验的结构标杆。S 在连续 4-token 块上选 top-4 加自身块，仍计算稠密 QK 后遮蔽。它还把 PE 加入 V 和第一条残差。现有结果反映这些改动的合效应。 |
| 小目标与类别 | B 的小目标几何 R75 在编码器全候选、Top-300、D3 分别为 53.197%、48.386%、50.757%。短边 <8 px 的 D3 同类 R75 为 B 27.674%、S 27.359%。best 逐类 AP 从 B 到 S，awning-tricycle 为 12.777%→15.125%，truck 28.883%→30.169%，tricycle 24.554%→23.465%，bicycle 12.697%→12.515%。 | 总体 AP75 增长可与部分小类回退同时出现。分别观察编码器候选几何、Top-300 选择和分类排序。AIFI 能改变送入融合层的表征，各阶段指标均受后续网络影响。 |
| P5RoutedP3 | 截至 e295，峰值 32.142%@e250，末 10 轮均值比同期 S 低 0.184 pp。它用 P5 路由指导 P3 查询，对本格读 P3 细节、远格读摘要，并回写 P3。 | 有理由检验受限读取。主方案选 P4→P5 单向读取，P3 保留给原来的细节融合。未满 350 轮的结果单独比较。 |
| P3Subcell | 350 轮，峰值 31.979%@e259，末 20 轮均值 31.518%。它将 P3 子胞对比、方向和相位描述子并入全局注意力。 | 峰值仅高于 B 0.036 pp，后期均值低于 B。因此缩小细节可见范围，同时保留 P5 原有的语义读出。 |

早期参考把 BlockSparse 视作唯一超过 B 的路线，且将 V2–V19 概括为均已失败。最新诊断记录了上述跨尺度变体，也注明 V10/V13 尚无曲线。B/S 历史上均有 seed 0 记录，但 S 的 model 字段指向 last，且两者落盘 nbs 不同。单次峰值差不能推定同初始化、跨种子的增益。[最新训练诊断](FSV7_训练成绩与阶段诊断.md) · [结构汇总](FSV7_结构设计与论文依据.md) · [早期 AIFI 参考](reference/AIFI改进位置详解.md) · [同协议阶段诊断](reference/RTDETR_VisDrone_四组权重分阶段诊断.md)

## 特征流与实现

| 640×640 输入，省略 batch 维 | 经过的层 |
| --- | --- |
| P4，384×40×40，stride 16 | L6 向 L10 提供局部 K/V，同时沿原路径进入 L13。 |
| P5，256×20×20，stride 32 | L8 的 384 通道经 L9 投影至 256。L10 接收显式索引 [6, 9]，解析器传入 [384, 256]，将输出通道登记为 256。 |
| 编码后的 P5，256×20×20 | L10 只输出一张图。L11 形成 Y5，L17 CCFFP2V7 仍接收 [2, 4, 16]。L24 从 [17, 20, 23] 读取 256 通道的 80²、40²、20² 特征并输出 300 个查询。 |

1. **先得到带全局语境的 P5 查询。** 沿用 B 的 8 头、全长 400 的 MHA、仅用于 Q/K 的正弦 PE、内容 V 和第一层 post-norm，得到特征 T。此时模型仍可读整幅图。骨干已有多尺度深度卷积、聚焦线性注意力与 StarFFN，L17 已融合 P2 细节。新增连接只在 L10 为粗网格提供尺度内缺失的中心与周围对比。
2. **在两个空间集合中分别归一化。** 将 T 投影成总宽度 64 的 4 头查询，将 P4 一次投影为 64 维 K 和 64 维 V。对于 P5 的 (y,x)，用步幅 2 的 4×4 窗口收集以 P4 的 [2y:2y+2,2x:2x+2] 为核心的 4 格，以及外围至多 12 格。64 输入像素宽的窗口按特征索引对齐。每头以相同的 Q、K 及缩放点积计算两组分数，加上零初始化的 16 个可学习相对位置偏置，使各头可选择不同方向。相对偏置共 64 个参数。图外元素屏蔽，角点只有 5 个有效环带位置。单个 P5 格没有有效环带时复用中心权重，得到零增量。
3. **差分只更新 P5。** 对于中心和环带，分别计算加权值 C 和 R，共享同一 V 投影。令 U = T + g ⊙ W(C−R)，随后用原 1024 维 GELU FFN 计算 LN(U + FFN(U))。每通道 g = 0.5 × sigmoid(a)，从 0.125 启动。小的非零初值让新支路从首步获得梯度，限制初期写入系数。恒定的 P4 值在任意有效窗口相消。邻车进入环带或目标跨格时，有用信号也可能被抵消，需按密集度、短边和类别复验。

与邻近历史方案相比，BlockSparseV18 用块路由从整张 P4 选 K/V，现有曲线到 e17。DirectionalRelation 用 P4 方向描述修正 P5 的全局注意力分数，现有曲线到 e27。仓库的 DiffAttn 在同一张 P5 上以两套 Q/K 计算全局差分。本方案将有符号读出限制在单个 P4 窗口，保留全局注意力作共享语义主路。这样可在相同空间范围、参数量与计算图上单独检验“中心减环带”的贡献。[V18](../ultralytics/nn/extra_modules/aifi_block_sparse_v18.py) · [DirectionalRelation](../ultralytics/nn/extra_modules/aifi_directional_relation.py) · [DiffAttn](../ultralytics/nn/extra_modules/aifi_differential.py)

## 原始论文与迁移边界

| 论文 | 原始机制与本次采用的部分 |
| --- | --- |
| Mo 等，*ORSATR-X: A Foundation Model based on Differential-and-Excitation Networks for Optical Remote Sensing Object Recognition*，CVPR 2026 | WLA 在遥感基础模型旁路中用中心周边对比和方向梯度增强低对比边界。这里采用中心和周围的比较，改用 P5 内容查询决定两组 P4 读数。论文给出的作者仓库核验时仅有 README，代码待发布。[论文](https://openaccess.thecvf.com/content/CVPR2026/html/Mo_ORSATR-X_A_Foundation_Model_based_on_Differential-and-Excitation_Networks_for_Optical_CVPR_2026_paper.html) · [官方项目](https://github.com/Ayniiii/ORSATR-X) |
| Ye 等，*Differential Transformer*，ICLR 2025 | 原作用两套 Q/K 在同一序列上独立 softmax，用学习系数对两图作差，实验面向语言建模。此处共享 Q/K，把归一化分配给两个互斥空间集合，固定以 1 相减，使常量 V 能够相消。[论文](https://proceedings.iclr.cc/paper_files/paper/2025/hash/00b67df24009747e8bbed4c2c6f9c825-Abstract-Conference.html) · [官方代码](https://github.com/microsoft/unilm/tree/master/Diff-Transformer) |
| Li 等，*Lite DETR: An Interleaved Multi-Scale Encoder for Efficient DETR*，CVPR 2023 | 多尺度编码器的 key-aware deformable attention 在采样点取 K 和 V，由内容相关性参与定权。这里保留高层查询读细层 K/V 的原则，只读固定 4×4 索引，无需学习偏移。每个查询只引入 16 个 P4 位置的打分。[论文](https://openaccess.thecvf.com/content/CVPR2023/html/Li_Lite_DETR_An_Interleaved_Multi-Scale_Encoder_for_Efficient_DETR_CVPR_2023_paper.html) · [官方代码](https://github.com/IDEA-Research/Lite-DETR) |

## 验证与开销

仓库根目录，PowerShell。下面两条命令已运行成功，验证脚本同时检查 B 和主方案。

```powershell
& 'D:/Anaconda/envs/RTDETR/python.exe' -B train.py --help
& 'D:/Anaconda/envs/RTDETR/python.exe' -B -m tools.verify_p4_center_surround
```

本机环境为 PyTorch 2.0.1+cu118、torchvision 0.15.2+cu118、SciPy 1.10.1、THOP 0.1.1。仓库 RTDETR、RTDETRTrainer、原损失与 HungarianMatcher 均成功加载。dataset/data.yaml 的十类和训练/验证路径已核对，本机分别有 6,471 / 548 张图。

| CPU、FP32、batch 1，640×640，未融合模型 | B | P4CenterSurround | 差值 |
| --- | ---: | ---: | ---: |
| 整模参数 | 17,612,100 | 17,694,340 | +82,240（+0.467%） |
| L10 参数 | 789,760 | 872,000 | +82,240 |
| 仓库 get_flops，THOP MAC×2，GFLOPs | 75.251849 | 75.435350 | +0.183501 |
| PyTorch CPU profiler，with_flops=True，GFLOPs | 76.331518 | 76.516811 | +0.185293（+0.243%） |
| 两个合成目标的原损失，有限梯度张量数 | 515.404724，640/640 | 500.602478，645/645 | 新分支五个参数张量均有非零梯度 |

两个计数器都在实际 640 输入上执行了整模前向。THOP 主要统计带 hook 的模块，会遗漏函数式注意力乘积。PyTorch 本次实际计入 conv2d、mm、addmm、bmm、add、mul，局部 einsum 的矩阵乘落在 bmm 中。softmax、归一化、FFT、grid_sample、unfold/im2col、掩码、部分逐元素运算和数据搬运均未完整计价。按单图手算新支路的主要乘加为 91.7504 M（K/V、Q、输出投影）加 0.8192 M（打分与 V 聚合）。局部 K/V 展开张量为 400×16×128 个元素，FP32 约 3.125 MiB/图，训练还需梯度及中间张量。全局 P5 分支仍有二次项。未实测峰值显存或延迟。

独立逐层前向抓取确认 L6/L9/L10、L11、L17/L20/L23 及最终 [1,300,14] 形状。可复跑脚本校验新旧 YAML 的唯一结构差异为 L10，并用显式二维取样逐格核对长方形输入的中心与环带，覆盖边界和 1×1 退化情况。非均匀 P4 能改变输出，恒定 P4 的增量在浮点容差内为零，置零读出投影后，共享权重的 L10 与原生 AIFI 逐元素一致。随机张量和两个框仅用于检测数值通路；此处没有新模型的 VisDrone AP。

训练入口示例（350 轮正式训练待运行）：

```powershell
python train.py --model ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P4CenterSurround.yaml --name rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P4CenterSurround --device 0
```

## 最小配对消融

1. **先复验 B、S、主方案。** 固定本地 VisDrone train/val、增强和数据次序，640 输入、350 轮、batch 4、AdamW、lr0 与 weight decay 均 1e-4、AMP 关、相同学习率计划。使用同一代码版本、相同从零启动策略，不续训。当前训练器建优化器时设 nbs=batch_size，batch 4 时有效 nbs=4、accumulate=1。按种子 0/1/2 进行配对；每个种子复制共同层初始化（包括骨干、融合与解码器，S 的 QKV 与 out 投影按等价参数映射），新支路独立固定初始化种子，数据采样随机源单独固定。
2. **分解 S。** 以 B（稠密、PE 仅 Q/K）和 S（块掩码、PE 也进 V 和第一残差）为两个格点，补上“稠密 + S 的 PE 流”和“V1 掩码 + B 的 PE 流”，组成 2×2。统一投影、规范化、FFN 和初始化，两个带掩码的模型始终以同一规则从 X+PE 的块均值产生路由。横向、纵向分别估计条件效应，并报告交互项。若 V 和残差合并因子有作用，可再各自单开。
3. **分解主方案。** 首个对照保留相同窗口、Q/K/V、偏置、门和计算流程，只把 C−R 改为 C+R，区分有符号对比与多读上下文。第二个对照冻结全零的相对位置偏置，检验组内方位信息的贡献。若还需分解内容选择，再将两组点积 logits 置零并保留同一位置偏置，使空间支持与参数接口一致。
4. **预先固定评估。** 以项目 mAP50–95 为主，同时报告 mAP50、AP75、全部十类 AP 和小目标 AP。每组报告 best、e350、末 20 均值及同种子差、均值与离散度。按同一规则保存 best；冻结权重复评统一为 548 图、38,759 GT、640×640 拉伸、RGB/255、FP32、300 输出、无 NMS 或置信截断。小目标按输入尺度 sqrt(w×h)<32，另列短边 <8 px；在编码器全候选、Top-300 和 D3 分别记录几何/同类 R75，隔离检查选择与分类排序。分尺寸 AP 应使用同一匹配与忽略规则。
