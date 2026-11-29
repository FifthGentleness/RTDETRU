# FSV7 第三创新点：P5 自适应椭圆空间先验

## 基线的特征流

这里的 `r18` 是配置系列名。实际骨干是交替步长卷积与 `C2f_DSAWACGA_v5`，在 P2/P3/P4/P5 的块重复次数为 1/1/1/3。DSAWACGAv5 已把小波调制的多尺度深度卷积分支、分组聚焦线性注意力及空间门控 FFN 用于各阶段。以 `640×640` 输入为例，以下尺寸省略 batch 维。 [基线 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml) · [DSAWACGAv5 源码](../ultralytics/nn/extra_modules/dsawacga_v5.py)

| 路段 | 源层与运算 | 输出 `C×H×W` |
| --- | --- | --- |
| 骨干 | 层 2/4/6/8 输出 P2/4、P3/8、P4/16、P5/32 | `128×160×160` / `256×80×80` / `384×40×40` / `384×20×20` |
| P5 尺度内交互 | P5 → 层 9 无激活 `1×1` 投影 → 层 10 AIFI → 层 11 `1×1` 输出 Y5 | `256×20×20` |
| 自顶向下 FPN | Y5 上采样，与 P4 投影拼接，经 RepC3 和横向卷积输出层 16 的 Y4 | `256×40×40` |
| P2SPDOKMFSV7 | 层 17 接收骨干 P2、P3 和 Y4。SPDConv 把 P2 的空间子像素转入通道并下采样到 P3 网格，拼接得 640 通道；160 通道进局部增强、大核与频域调制残差，480 通道旁路，再融合为 f3 | `256×80×80` |
| 自底向上 PAN | f3 下采样拼 Y4 → 层 20 的 f4，再下采样拼 Y5 → 层 23 的 f5 | `256×40×40` / `256×20×20` |
| 解码 | 层 24 接收 `[f3, f4, f5]`，原生 `RTDETRDecoder`，300 query，3 层解码 | 10 类 |

AIFI 的输入只有投影后的 stride-32 P5。其 8 头稠密注意力在 400 个 token 上全局归一化，固定二维正弦位置编码加到 Q/K 的输入。随后是两次残差和 LayerNorm，FFN 为 `256→1024→256`。Y5 既直接进入末级 PAN，也经 Y4 间接影响 f3/f4。P2 和 P3 的高分辨率信息在后续融合进入解码器。 [原生 AIFI](../ultralytics/nn/modules/transformer.py) · [CCFFP2V7](../ultralytics/nn/extra_modules/hybrid_encoder_p2_spd_okm_fs_v7.py)

## 证据与方案取舍

BlockSparse V1 的 350 轮峰值为 **32.189% mAP50–95**，同一轮 mAP50 为 **51.683%**，比基线各自最佳 mAP50–95 轮次分别高 **0.246** 和 **0.224** 个百分点。同协议固定权重复评的 AP75 由 **33.051%** 到 **33.548%**。V1 还改变了位置编码进入 V 和残差的方式，单独的掩码作用无法从这组比较确定。P5RoutedP3 一度超过同预算基线，P3Subcell 后期回落。DirectionalRelation 和 DualAxisEntmax 在可用同轮窗口均落后。 [历史复核](FSV7_AIFI_历史实验复核.md) · [训练与失败复盘](FSV7_全量训练结果与失败复盘_20261106.md) · [固定权重诊断](RTDETR_VisDrone_四组权重分阶段诊断_20261130.md)

结构上，基线的绝对位置编码提供位置线索，注意力 logit 没有显式的相对距离、方向或随内容变化的作用范围。P5 的粗尺度语义会沿 Y5 扩散到两条融合路径，若背景或邻近实例在相同语义上竞争，局部实例上下文可能被稀释。这是待测假设。P5 的 stride 限制了可用几何分辨率，因此把改动放在 P5 的 token 间取证范围，P2/P3 分支继续提供细节。多加一条卷积、频域或跨尺度分支，与现有骨干和颈部的重合更大，也会同时改变可见信息及融合方式。

| 原始论文 | 机制、适配性与证据范围 |
| --- | --- |
| Hajimiri 等，*Locality-Attending Vision Transformer*，ICLR 2026 | 每个 query 预测高斯宽度和幅值，并在稠密 logit 上加高斯形状的正偏置。直接对应可变邻域。论文验证了经图像级预训练后的分割迁移，未报告检测框 AP。 [会议论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/e71e440a5d5af1529c948dbf1c2ec52a-Abstract-Conference.html) · [官方代码](https://github.com/sinahmr/LocAtViT) |
| Mao 等，*Learning Spatial Decay for Vision Transformers*，AAAI 2026 | 曼哈顿衰减结合内容门控，提供数据依赖空间衰减的依据。前段轴向分解适用于高分辨率层，对 400 token 的 P5 没有同等计算必要性。验证范围是分类和生成，未核实官方代码。 [出版论文](https://ojs.aaai.org/index.php/AAAI/article/download/37739/41701) |
| Yu 等，*ComRoPE: Scalable and Robust Rotary Position Embedding Parameterized by Trainable Commuting Angle Matrices*，CVPR 2025 | 训练可交换角度矩阵以增强相对位置编码，视觉验证是 ImageNet-1K 分类和分辨率泛化。它能提供位移表达，直接调节不同内容所需的空间范围更贴近这里的定位假设。 [会议论文](https://openaccess.thecvf.com/content/CVPR2025/html/Yu_ComRoPE_Scalable_and_Robust_Rotary_Position_Embedding_Parameterized_by_Trainable_CVPR_2025_paper.html) · [官方代码](https://github.com/Longin-Yu/ComRoPE) |
| Fan 等，*RMT: Retentive Networks Meet Vision Transformers*，CVPR 2024 | 按曼哈顿距离衰减，在早期阶段分解轴向注意力。原文报告 COCO 检测框 AP 和 MaSA 消融，提供检测迁移的相关先例。该结果来自整体骨干。 [会议论文](https://openaccess.thecvf.com/content/CVPR2024/papers/Fan_RMT_Retentive_Networks_Meet_Vision_Transformers_CVPR_2024_paper.pdf) · [官方代码](https://github.com/qhfan/RMT) |
| Kim 等，*Understanding Gaussian Attention Bias of Vision Transformers Using Effective Receptive Fields*，BMVC 2023 | 为同层各位置使用可学习的高斯偏置，提供静态几何对照的依据。原文包含 COCO 检测实验。 [会议论文](https://proceedings.bmvc2023.org/214/) · [官方代码](https://github.com/kmbmjn/GaussianAttentionBias) |
| Heo 等，*Rotary Position Embedding for Vision Transformer*，ECCV 2024 | 从 Q/K 旋转引入相对位置，对分辨率泛化和下游任务有证据。仓库 mHCPFBSA 已将混合二维 RoPE 与稀疏、残差和 FFN 同时改动，缺少单因素结果。 [会议论文](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/01584.pdf) · [官方代码](https://github.com/naver-ai/rope-vit) |

仓库里最接近的 `DualAxisEntmax` 同时用了内容相关的各向同性高斯正偏置、列竞争和 entmax 精确置零。`TGHBSA` 在并行超图分支中用锚点距离调节块聚合。`DirectionalRelation` 已将 P4 方向对比关系打包进 SDPA 的 Q/K。当前方案复用这一计算思路来精确表达 **P5 原坐标上的二次相对位移**，改动的变量集中在同尺度空间偏置。 [DualAxisEntmax](../ultralytics/nn/extra_modules/aifi_dual_axis_entmax.py) · [TGHBSA](../ultralytics/nn/extra_modules/aifi_tg_hbsa.py) · [DirectionalRelation](../ultralytics/nn/extra_modules/aifi_directional_relation.py)

## 主方案与消融

`AIFI_SpatialPrior` 延用原始正弦位置编码、Q/K/V 和输出投影、残差、归一化及 GELU FFN。前 4 个头在语义 logit 上加二维椭圆对数高斯先验，其余 4 个头仅使用原有语义 logit。所有头仍计算整张 P5 网格的稠密 softmax。每个空间头用当前 query 对应的 P5 内容预测两条主轴的精度和旋转角度，零初始化预测权重使其起点与弱静态先验一致。两条轴允许沿目标长边聚合更宽的上下文，并降低短边相邻实例的干扰，4 个无衰减头继续提供远处语义。 [实现](../ultralytics/nn/extra_modules/aifi_spatial_prior.py) · [模型配置](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-SpatialPrior.yaml)

令 query/key 网格坐标为 $p_i,p_j$，用最长网格边归一化，令 $M_i$ 为由两个正精度和旋转角得到的矩阵。加至注意力 logit 的偏置是 $-(p_j-p_i)^\top M_i(p_j-p_i)$。展开后，去掉对当前行 softmax 无影响的 query 常数项，余项可与 key 的 $[x_j^2,x_jy_j,y_j^2,x_j,y_j]$ 做内积。实现把这 5 项并入 Q/K，按对齐补 3 维，再应对 SDPA 的宽度缩放。V 补零后切回 32 维。该实现避免额外构造浮点稠密偏置矩阵，注意力复杂度仍是二次的。椭圆精度约束在 0 到 16，旋转角限制在 ±90°，初始精度为 0.4 到 1.0。极端窄头可能降低远距离取证，额外维度也可能改变 SDPA 后端选择，推理延迟取决于实际硬件和 PyTorch 版本。

| 对照 | 层 10 配置 | 验证的问题 |
| --- | --- | --- |
| 原双创新基线 | `AIFI, [1024, 8]` | 无显式相对衰减的稠密对照 |
| 静态先验 | `AIFI_SpatialPrior, [1024, 8, 4, false]` | 引入可学习椭圆先验是否有收益 |
| 主方案 | `AIFI_SpatialPrior, [1024, 8, 4]` | 图像与 query 内容自适应是否有额外收益 |
| 历史标杆复现 | 已有 `AIFI-BlockSparse` 配置 | 受控重跑后判断与既有最佳方法的差距 |

前三组构成最小消融。需要单测保留全局头的作用时，将空间头数改成 `8`。以同一 VisDrone train/val、`640×640`、350 轮、从 YAML 冷启动、相同 batch/优化器/AMP/增强和配对种子运行。每个种子可从同一份随机初始化复制公用名字和形状的张量，避免新增参数改变后续层所取的随机数。优先报告 mAP50–95、同一检查点的 mAP50、AP75 和各类 AP，记录末 20 轮均值及跨种子波动。新结构的检测精度仍待正式训练验证。

```powershell
python train.py --model ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-SpatialPrior.yaml --name fsv7-aifi-spatial-prior --device 0
```

## 实际验证

使用本机 `RTDETR` Conda 环境的 Python、PyTorch 2.0.1+cu118。两个模型均由 `RTDETR(yaml)` 构建。解析后的 YAML 仅层 10 的类型及参数变化。FP32 CPU 输入 `[1, 3, 640, 640]` 时，层 9/10/11 都是 `[1, 256, 20, 20]`，两版解码器的预测都是有限的 `[1, 300, 14]`。基线随机权重载入主方案时，仅空间先验和自适应投影两项为新参数。

| 640 输入，batch 1 | 原基线 | SpatialPrior | 差值 |
| --- | ---: | ---: | ---: |
| 模型参数量 | 17,612,100 | 17,615,184 | +3,084（+0.0175%） |
| AIFI 参数量 | 789,760 | 792,844 | +3,084 |
| CPU profiler 可计数算子 GFLOPs | 76.331518 | 76.375078 | +0.043560（+0.0571%） |
| 仓库 THOP 摘要 GFLOPs | 75.251849 | 75.254307 | +0.002458 |

CPU profiler 对同一尺寸的实际前向开启 `with_flops=True`，SDPA 使用 math 后端。统计覆盖卷积、矩阵乘法和部分逐元素运算，未覆盖 FFT、`grid_sample` 等。仓库 THOP 只在差值中反映新增线性层主项，缺少函数式注意力的计数。单独按两次注意力矩阵乘法估算，头宽 `32→40` 增加 $2\times 2\times 400^2\times 8\times 8=40.96$ MFLOPs，按一次乘加计 2 FLOPs。表中数据没有用于估计 GPU 延迟。

- 640 整模训练模式使用同一 `RTDETRDetectionLoss` 和单张合成标注图运行 `loss.backward()`，基线 640/640、主方案 642/642 个参数梯度张量有限。主方案静态先验和自适应投影的梯度范数分别约为 0.0945 和 1.2942。
- 矩形网格上，把二次相对偏置直接加进稠密 logit，再与打包 SDPA 的输出比较。静态四头、自适应四头和自适应八头的 FP32 最大绝对误差均低于 `1.4e-7`。`spatial_heads=0` 与原 AIFI 在相同权重下逐位一致。
- RTX 3050 Laptop 上，两版 640 整模 FP32 推理均输出有限的 `[1, 300, 14]`。AIFI 另用 `[1, 256, 20, 20]` FP16 输入在 CUDA autocast 下验证前向和反向，输出、输入梯度和两组新权重的梯度均有限，两组新权重的梯度非零。
- 未进行正式 VisDrone 训练、验证集 AP 测量和部署延迟测量。
