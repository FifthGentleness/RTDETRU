# FSV7 结构设计与论文依据

本文按 YAML 说明设计和改动位置。训练成绩、B/S 差值、失败风险与停续训判断查 [FSV7 训练成绩与阶段诊断](FSV7_训练成绩与阶段诊断.md)。

## 1. 基线结构与两项已集成创新

| 部件 | 原生 R18 参照 | 双创新基线 B 在 640 输入下的落点 |
| --- | --- | --- |
| 骨干 | 原生 R18 使用 PResNet 分阶段 BasicBlock。 | L2/4/6/8 使用 C2f_DSAWACGA_v5，P2–P5 的步长为 4/8/16/32，形状依次为 128×160×160、256×80×80、384×40×40、384×20×20。C2f 内把小波调制的多尺度深度卷积、分组聚焦线性注意力、SE 和带空间门控的 StarFFN 组合起来。 |
| P5 AIFI | 只对投影后的最高尺度做尺度内注意力。 | L9 投影到 256 通道。L10 在 20×20 的 P5 上做 8 头全局注意力，正弦位置编码加至 Q/K，FFN 宽度为 1024。输出经 L11 得到 Y5。 |
| P2 注入与融合 | 原 FPN/PAN 融合 P3–P5。 | L17 读取 L2/L4/L16。SPD 把 P2 对齐到 stride 8，与 P3、上采样 Y4 拼成 640 通道。160 通道走局部差分、大核、频率/空间调制和恒等残差，480 通道旁路，最后融合为 f3。PAN 输出 f4/f5 并用上 Y4/Y5。 |
| Query 与解码 | 原生类别分数排序与多尺度可变形交叉注意力。 | L24 读 L17/L20/L23，通道均 256，步长为 8/16/32。300 个 query，8 头，每尺度每头 4 个采样点，3 层解码。 |
| 训练目标 | VFL 分类、L1 和 GIoU，Hungarian 匹配。 | B 保留原生损失，常规权重 VFL/L1/GIoU 为 1/5/2；修改损失的派生 YAML 通过顶层 loss_name/loss_params 等字段进入损失插件。 |

[原生 R18 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml) · [B 的 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml) · [骨干实现](../ultralytics/nn/extra_modules/dsawacga_v5.py) · [融合实现](../ultralytics/nn/extra_modules/hybrid_encoder_p2_spd_okm_fs_v7.py) · [原生 AIFI](../ultralytics/nn/modules/transformer.py#L74) · [损失选择](../ultralytics/nn/tasks.py#L459)

## 2. 论文依据与仓库实现的对应关系

| 原始文献 | 在 FSV7 中的对应位置 |
| --- | --- |
| Zhao 等，*DETRs Beat YOLOs on Real-time Object Detection*，CVPR 2024 | RT-DETR 混合编码器和解码基本框架。仓库 R18 的具体通道、层数和排序实现以 YAML 与源码为准。 [论文](https://openaccess.thecvf.com/content/CVPR2024/html/Zhao_DETRs_Beat_YOLOs_on_Real-time_Object_Detection_CVPR_2024_paper.html) · [官方代码](https://github.com/lyuwenyu/RT-DETR) |
| Han 等，*FLatten Transformer: Vision Transformer using Focused Linear Attention*，ICCV 2023 | DSAWACGAv5 全局分支的聚焦线性注意力与 V 的局部补充思路。仓库把它和小波调制 DSA、SE、StarFFN 组合。 [论文](https://openaccess.thecvf.com/content/ICCV2023/html/Han_FLatten_Transformer_Vision_Transformer_using_Focused_Linear_Attention_ICCV_2023_paper.html) · [官方代码](https://github.com/LeapLabTHU/FLatten-Transformer) |
| Ma 等，*Rewrite the Stars*，CVPR 2024 | DSAWACGAv5 的 StarFFN 借鉴逐元素乘法，具体多尺度空间门控是本地组合。 [论文](https://openaccess.thecvf.com/content/CVPR2024/papers/Ma_Rewrite_the_Stars_CVPR_2024_paper.pdf) |
| Sunkara 与 Luo，*No More Strided Convolutions or Pooling: A New CNN Building Block for Low-Resolution Images and Small Objects*，ECML PKDD 2022 | CCFFP2V7 用 SPD 将 P2 子像素移到通道维，再融入 P3。FSV7 并行旁路和融合通道分配来自仓库。 [出版论文](https://doi.org/10.1007/978-3-031-26409-2_27) |
| Cui 等，*Omni-Kernel Network for Image Restoration*，AAAI 2024 | CCFFP2V7 借鉴多形状大核和频率分支。FSV7 的 DCFM 直加、FreqScale 次级精修和恒等路径由仓库组合。 [论文](https://doi.org/10.1609/aaai.v38i2.27907) · [官方代码](https://github.com/c-yn/OKNet) |
| Wang 等，*Block-Sparse Global Attention for Efficient Multi-View Geometry Transformers*，CVPR 2026 | BlockSparse V1 的块级路由是对稀疏思想的迁移。FSV7 使用 P5 连续 4-token 块、块均值、共享 top-4 与保留自身块，并构造稠密分数后遮蔽。 [论文](https://openaccess.thecvf.com/content/CVPR2026/papers/Wang_Block-Sparse_Global_Attention_for_Efficient_Multi-View_Geometry_Transformers_CVPR_2026_paper.pdf) · [作者项目页](https://brianwang00001.github.io/sparse-vggt/) |
| Yuan 等，*Native Sparse Attention*，ACL 2025；Woo 等，*ConvNeXt V2*，CVPR 2023 | HNSA 借鉴粗细两级压缩与选择及 GRN，在仓库中分别落到 L11 的 P5 粗细 readout、L14 的 P4 稀疏融合和 ConvGRN-FFN。 [NSA](https://aclanthology.org/2025.acl-long.1126/) · [ConvNeXt V2](https://openaccess.thecvf.com/content/CVPR2023/html/Woo_ConvNeXt_V2_Co-Designing_and_Scaling_ConvNets_With_Masked_Autoencoders_CVPR_2023_paper.html) |
| Zhang 等，*VarifocalNet: An IoU-Aware Dense Object Detector*，CVPR 2021 | B 保留 VFL 分类。后续质量目标、排序权重、DSAW、L1/IoU 和匹配改动按各自 YAML 区分。 [论文](https://openaccess.thecvf.com/content/CVPR2021/html/Zhang_VarifocalNet_An_IoU-Aware_Dense_Object_Detector_CVPR_2021_paper.html) |

外部论文提供的是具体算子或机制的依据。DSAWACGAv5、CCFFP2V7 和多数组合消融是本仓库实现。对未核实的论文关系，配置条目标注仓库原有线索，论文关系不明确时省略。

## 3. 代表性派生配置怎么读

- **AIFI 通常从 L10 改起。** BlockSparse V1 改路由，SpatialPrior 改注意力的空间 logit，FFN 系列改 token 变换。P5RoutedP3、P3Subcell 和 HNSA 还接入 P3/P4 或改写后续接线，需按实际层级消融。
- **Decoder 改 L24 或它的输入。** FSGSA/RGCSA 改 query 自注意力；P3EdgeRead 改边缘证据进入框头的方式；P2Proposal32 新增 P2 独立提议，训练和推理槽位要分开核对。
- **损失与匹配主要改 YAML 顶层键。** DSAW 侧重尺度/质量/几何调度；IoU 插件改回归度量，有些复合配置也改分类、匹配器或辅助监督。
- **X 系列是试验编号。** X001–X080 主要作原 B 框架的结构/配置对照，X081–X100 多为 S 框架上的组合，X091 无对应文件。组合变体的位置差值以实际 YAML 为准。

[AIFI 改进位置](reference/AIFI改进位置详解.md) · [Decoder 改进位置](reference/Decoder改进位置详解.md) · [损失细节](reference/损失函数全解析_原生RTDETR与DSAW系列.md)

## 4. 逐配置索引

每个编号跳转到对应配置的完整差异。数值和层号从当前 YAML 读取，层声明格式是 [from, repeats, module, args]。构造签名列的是 Python 源码定义，解析器注入的通道和连接参数见 [parse_model](../ultralytics/nn/tasks.py)。论文线索来自原 YAML 或源码注释，已列出的论文依据另作标注。 [全仓库配置总览](原生配置和文件总结/配置文件模块改进总结.md)。

| 位置 | 配置数 | 详情 |
| --- | ---: | --- |
| 双创新基座 | 1 | [查看](#配置分组-1) |
| AIFI 与跨尺度结构 | 86 | [查看](#配置分组-2) |
| 解码器与 Query | 9 | [查看](#配置分组-3) |
| 训练损失与匹配 | 68 | [查看](#配置分组-4) |
| 其他实现与复合变体 | 12 | [查看](#配置分组-5) |
| X 系列配置与组合 | 99 | [查看](#配置分组-6) |

## 5. YAML 配置详情

### 配置分组-1

**双创新基座（1）**

| 配置 | 文件 | 详情 |
| --- | --- | --- |
| B · 双创新基础版 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml) | [查看](#yaml-275) |

#### YAML-275

**B · 双创新基础版** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml)

- **设计与用途。** 双创新基线 B，以 DSAWACGAv5 替换 R18 骨干的特征提取，以 CCFFP2V7 注入 P2 细节。P5 的 AIFI、RT-DETR 解码与检测损失作为派生实验的结构和训练对照。
- **改动范围。** 基线参考。实际 YAML 声明 backbone 9 层、head 16 层。
- **源码中的文献线索。** (FLatten: Vision Transformer using Focused Linear Attention, ICCV 2023) / https://github.com/ultralytics/yolov5/blob/0c8de3fca4a702f8ff5c435e67f378d1fce70243/models/tf.py#L307-L309 / See this PR for details: https://github.com/ultralytics/ultralytics/pull/1695

**骨干层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| — | L0 `[-1, 1, "Conv", [64, 3, 2]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml#L32) |
| — | L1 `[-1, 1, "Conv", [128, 3, 2]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml#L33) |
| — | L2 `[-1, 1, "C2f_DSAWACGA_v5", [128]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml#L34) |
| — | L3 `[-1, 1, "Conv", [256, 3, 2]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml#L35) |
| — | L4 `[-1, 1, "C2f_DSAWACGA_v5", [256]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml#L36) |
| — | L5 `[-1, 1, "Conv", [384, 3, 2]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml#L37) |
| — | L6 `[-1, 1, "C2f_DSAWACGA_v5", [384]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml#L38) |
| — | L7 `[-1, 1, "Conv", [384, 3, 2]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml#L39) |
| — | L8 `[-1, 3, "C2f_DSAWACGA_v5", [384]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml#L40) |

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| — | L9 `[-1, 1, "Conv", [256, 1, 1, "None", 1, 1, false]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml#L44) |
| — | L10 `[-1, 1, "AIFI", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml#L45) |
| — | L11 `[-1, 1, "Conv", [256, 1, 1]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml#L46) |
| — | L12 `[-1, 1, "nn.Upsample", ["None", 2, "nearest"]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml#L49) |
| — | L13 `[6, 1, "Conv", [256, 1, 1, "None", 1, 1, false]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml#L50) |
| — | L14 `[[-2, -1], 1, "Concat", [1]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml#L51) |
| — | L15 `[-1, 3, "RepC3", [256, 0.5]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml#L52) |
| — | L16 `[-1, 1, "Conv", [256, 1, 1]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml#L53) |
| — | L17 `[[2, 4, 16], 1, "CCFFP2V7", [256, 128]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml#L57) |
| — | L18 `[-1, 1, "Conv", [256, 3, 2]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml#L60) |
| — | L19 `[[-1, 16], 1, "Concat", [1]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml#L61) |
| — | L20 `[-1, 3, "RepC3", [256, 0.5]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml#L62) |
| — | L21 `[-1, 1, "Conv", [256, 3, 2]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml#L65) |
| — | L22 `[[-1, 11], 1, "Concat", [1]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml#L66) |
| — | L23 `[-1, 3, "RepC3", [256, 0.5]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml#L67) |
| — | L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml#L69) |

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `nc` | `10` | `10` | — |
| `scales` | `{"l": [1.0, 1.0, 1024]}` | `{"l": [1.0, 1.0, 1024]}` | — |

**实现入口与构造签名**

- [Conv](../ultralytics/nn/extra_modules/SFSConv.py#L18) · `Conv(c1, c2, k=1, s=1, p=None, g=1, d=1, act=True)` · `forward` 由本类实现。
- [Conv](../ultralytics/nn/extra_modules/mhafyolo.py#L15) · `Conv(in_channels, out_channels, kernel_size=1, stride=1, groups=1, bias=False)` · `forward` 由本类实现。
- [Conv](../ultralytics/nn/modules/conv.py#L23) · `Conv(c1, c2, k=1, s=1, p=None, g=1, d=1, act=True)` · `forward` 由本类实现。
- [C2f_DSAWACGA_v5](../ultralytics/nn/extra_modules/dsawacga_v5.py#L281) · `C2f_DSAWACGA_v5(c1, c2, n=1, shortcut=False, g=1, e=0.5)`
- [AIFI](../ultralytics/nn/modules/transformer.py#L74) · `AIFI(c1, cm=2048, num_heads=8, dropout=0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。
- [Concat](../ultralytics/nn/modules/conv.py#L315) · `Concat(dimension=1)` · `forward` 由本类实现。
- [RepC3](../ultralytics/nn/modules/block.py#L242) · `RepC3(c1, c2, n=3, e=1.0)` · `forward` 由本类实现。
- [CCFFP2V7](../ultralytics/nn/extra_modules/hybrid_encoder_p2_spd_okm_fs_v7.py#L174) · `CCFFP2V7(ch_p2, ch_p3, ch_y4, hidden_dim=256, spd_out_ch=None, large_kernel=31, split_ratio=0.25, fs_group=16, fs_num_filters=4, fs_base_size=14, dcfm_theta=0.875, fs_reweight_ratio=0.25, fs_init_scale=0.01, act='silu', expansion=0.5, depth_mult=1)` · `forward` 由本类实现。
- [RTDETRDecoder](../ultralytics/nn/modules/head.py#L172) · `RTDETRDecoder(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=100, label_noise_ratio=0.5, box_noise_scale=1.0, learnt_init_query=False)` · `forward`, `_get_decoder_input`, `_reset_parameters` 由本类实现。
- [RTDETRDetectionLoss](../ultralytics/models/utils/loss.py#L336) · 构造参数由父类继承。 · `forward` 由本类实现。

### 配置分组-2

**AIFI 与跨尺度结构（86）**

| 配置 | 文件 | 详情 |
| --- | --- | --- |
| AIFI-AgentAttention | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-AgentAttention.yaml) | [查看](#yaml-002) |
| AIFI-AgentAttentionV2 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-AgentAttentionV2.yaml) | [查看](#yaml-003) |
| AIFI-ASB | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-ASB.yaml) | [查看](#yaml-004) |
| AIFI-ASConvFFN | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-ASConvFFN.yaml) | [查看](#yaml-005) |
| AIFI-BA | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BA.yaml) | [查看](#yaml-006) |
| AIFI-BinaryAttention | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BinaryAttention.yaml) | [查看](#yaml-007) |
| AIFI-BlockSparse-P2Proposal32 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse-P2Proposal32.yaml) | [查看](#yaml-008) |
| AIFI-BlockSparse-P2ProposalV2 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse-P2ProposalV2.yaml) | [查看](#yaml-009) |
| AIFI-BlockSparse-P5x512 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse-P5x512.yaml) | [查看](#yaml-010) |
| AIFI-BlockSparse-Pola | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse-Pola.yaml) | [查看](#yaml-011) |
| AIFI-BlockSparse-SLGM | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse-SLGM.yaml) | [查看](#yaml-012) |
| AIFI-BlockSparse | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse.yaml) | [查看](#yaml-013) |
| AIFI-BlockSparseQHGate | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseQHGate.yaml) | [查看](#yaml-014) |
| AIFI-BlockSparseV10 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV10.yaml) | [查看](#yaml-015) |
| AIFI-BlockSparseV11 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV11.yaml) | [查看](#yaml-016) |
| AIFI-BlockSparseV12 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV12.yaml) | [查看](#yaml-017) |
| AIFI-BlockSparseV13 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV13.yaml) | [查看](#yaml-018) |
| AIFI-BlockSparseV14 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV14.yaml) | [查看](#yaml-019) |
| AIFI-BlockSparseV15 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV15.yaml) | [查看](#yaml-020) |
| AIFI-BlockSparseV16 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV16.yaml) | [查看](#yaml-021) |
| AIFI-BlockSparseV17 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV17.yaml) | [查看](#yaml-022) |
| AIFI-BlockSparseV18 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV18.yaml) | [查看](#yaml-023) |
| AIFI-BlockSparseV19 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV19.yaml) | [查看](#yaml-024) |
| AIFI-BlockSparseV2 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV2.yaml) | [查看](#yaml-025) |
| AIFI-BlockSparseV3 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV3.yaml) | [查看](#yaml-026) |
| AIFI-BlockSparseV4 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV4.yaml) | [查看](#yaml-027) |
| AIFI-BlockSparseV5 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV5.yaml) | [查看](#yaml-028) |
| AIFI-BlockSparseV6 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV6.yaml) | [查看](#yaml-029) |
| AIFI-BlockSparseV7 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV7.yaml) | [查看](#yaml-030) |
| AIFI-BlockSparseV8 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV8.yaml) | [查看](#yaml-031) |
| AIFI-BlockSparseV9 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV9.yaml) | [查看](#yaml-032) |
| AIFI-C | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-C.yaml) | [查看](#yaml-033) |
| AIFI-CBKFFN | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-CBKFFN.yaml) | [查看](#yaml-034) |
| AIFI-CoPEBS | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-CoPEBS.yaml) | [查看](#yaml-035) |
| AIFI-CoupledGraph | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-CoupledGraph.yaml) | [查看](#yaml-036) |
| AIFI-CPAFFN | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-CPAFFN.yaml) | [查看](#yaml-037) |
| AIFI-DeformableDetail | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DeformableDetail.yaml) | [查看](#yaml-038) |
| AIFI-DFA | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DFA.yaml) | [查看](#yaml-039) |
| AIFI-DGMB | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DGMB.yaml) | [查看](#yaml-040) |
| AIFI-DHCFFN | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DHCFFN.yaml) | [查看](#yaml-041) |
| AIFI-DiffAttn | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DiffAttn.yaml) | [查看](#yaml-042) |
| AIFI-DiffAttnv2 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DiffAttnv2.yaml) | [查看](#yaml-043) |
| AIFI-DirectionalRelation | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DirectionalRelation.yaml) | [查看](#yaml-044) |
| AIFI-DTSBS | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DTSBS.yaml) | [查看](#yaml-045) |
| AIFI-DualAxisEntmax | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DualAxisEntmax.yaml) | [查看](#yaml-046) |
| AIFI-DWSA | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DWSA.yaml) | [查看](#yaml-047) |
| AIFI-ESSAttn | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-ESSAttn.yaml) | [查看](#yaml-048) |
| AIFI-HNSA | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-HNSA.yaml) | [查看](#yaml-049) |
| AIFI-HOPS | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-HOPS.yaml) | [查看](#yaml-050) |
| AIFI-InvDet | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-InvDet.yaml) | [查看](#yaml-051) |
| AIFI-LASER | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-LASER.yaml) | [查看](#yaml-052) |
| AIFI-LeaveOneOutRidge | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-LeaveOneOutRidge.yaml) | [查看](#yaml-053) |
| AIFI-mHCPFBSA | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-mHCPFBSA.yaml) | [查看](#yaml-054) |
| AIFI-MiTA | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-MiTA.yaml) | [查看](#yaml-055) |
| AIFI-MuViT | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-MuViT.yaml) | [查看](#yaml-056) |
| AIFI-Neighborhood | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-Neighborhood.yaml) | [查看](#yaml-057) |
| AIFI-P3Subcell | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P3Subcell.yaml) | [查看](#yaml-058) |
| AIFI-P5RoutedP3 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P5RoutedP3.yaml) | [查看](#yaml-059) |
| AIFI-P5RoutedP3V2 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P5RoutedP3V2.yaml) | [查看](#yaml-060) |
| AIFI-PDSF-BlockSparse | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-PDSF-BlockSparse.yaml) | [查看](#yaml-061) |
| AIFI-PDSF | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-PDSF.yaml) | [查看](#yaml-062) |
| AIFI-PRepBN | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-PRepBN.yaml) | [查看](#yaml-063) |
| AIFI-QHGate | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-QHGate.yaml) | [查看](#yaml-064) |
| AIFI-QKNorm | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-QKNorm.yaml) | [查看](#yaml-065) |
| AIFI-RABSA | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-RABSA.yaml) | [查看](#yaml-066) |
| AIFI-SAGFFN | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-SAGFFN.yaml) | [查看](#yaml-067) |
| AIFI-SET | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-SET.yaml) | [查看](#yaml-068) |
| AIFI-SigAttn | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-SigAttn.yaml) | [查看](#yaml-069) |
| AIFI-SLGM | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-SLGM.yaml) | [查看](#yaml-070) |
| AIFI-SpatialPrior | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-SpatialPrior.yaml) | [查看](#yaml-071) |
| AIFI-TGHBSA | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-TGHBSA.yaml) | [查看](#yaml-072) |
| AIFI-TokenSwap | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-TokenSwap.yaml) | [查看](#yaml-073) |
| AIFI-TWCBS | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-TWCBS.yaml) | [查看](#yaml-074) |
| AIFI-UPLiFT | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-UPLiFT.yaml) | [查看](#yaml-075) |
| AIFI_CondPEBlockSparse | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_CondPEBlockSparse.yaml) | [查看](#yaml-076) |
| AIFI_ContextCluster | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_ContextCluster.yaml) | [查看](#yaml-077) |
| AIFI_ForegroundGuided | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_ForegroundGuided.yaml) | [查看](#yaml-078) |
| AIFI_FoundationDistill | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_FoundationDistill.yaml) | [查看](#yaml-079) |
| AIFI_RegisterBlockSparse | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_RegisterBlockSparse.yaml) | [查看](#yaml-080) |
| AIFI_RegisterMemory | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_RegisterMemory.yaml) | [查看](#yaml-081) |
| AIFI_RetrievalAugmented | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_RetrievalAugmented.yaml) | [查看](#yaml-082) |
| AIFI_RetrievalBlockSparse | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_RetrievalBlockSparse.yaml) | [查看](#yaml-083) |
| AIFI_SelectiveScan | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_SelectiveScan.yaml) | [查看](#yaml-084) |
| HSB-P4Anchor | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-HSB-P4Anchor.yaml) | [查看](#yaml-126) |
| HSB-P4BlockSparse | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-HSB-P4BlockSparse.yaml) | [查看](#yaml-127) |
| HSB-P4Relocated | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-HSB-P4Relocated.yaml) | [查看](#yaml-128) |

#### YAML-002

**AIFI-AgentAttention** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-AgentAttention.yaml)

- **设计与用途。** P5 的 400 个 token 通过 49 个可学习 agent 做两阶段注意力；Q/K/V 都来自加了位置编码的特征，未加入 V2 的 DWConv 补充。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **源码中的文献线索。** Dongchen Han et al., ECCV 2024. arXiv:2312.08874

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_AgentAttention", [1024, 8, 49]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-AgentAttention.yaml#L45) |

**实现入口与构造签名**

- [AIFI_AgentAttention](../ultralytics/nn/extra_modules/aifi_agent_attention.py#L89) · `AIFI_AgentAttention(c1, cm=2048, num_heads=8, num_agents=49, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-003

**AIFI-AgentAttentionV2** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-AgentAttentionV2.yaml)

- **设计与用途。** 将 agent 数从 49 增至 144，位置编码只进 Q/K，从原 V 加 3×3 DWConv 局部补充。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** AIFI: AgentAttentionV2 (三处关键修复) / V2 修复 vs V1: / 修复1: V不含位置编码 (DETR设计约定: pos只控制注意力权重, 不污染聚合内容) / 修复2: agent数量从49增至144 (P5=20x20=400 tokens, 压缩比从8.2:1降至2.8:1)
- **仓库注释中的文献线索。** 修复3: 添加DWConv局部补充 (原论文核心组件, V1遗漏; 补偿全局低秩近似的局部信息丢失)

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_AgentAttentionV2", [1024, 8, 144]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-AgentAttentionV2.yaml#L34) |

**实现入口与构造签名**

- [AIFI_AgentAttentionV2](../ultralytics/nn/extra_modules/aifi_agent_attention_v2.py#L161) · `AIFI_AgentAttentionV2(c1, cm=2048, num_heads=8, num_agents=144, dropout=0.0, act=nn.GELU(), normalize_before=False, local_kernel_size=3)` · `forward` 由本类实现。

#### YAML-004

**AIFI-ASB** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-ASB.yaml)

- **设计与用途。** 保留原版掩码，对二维块摘要锚进行双向选择性状态空间扫描，门控后将锚上下文回写原图。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** AIFI 变体: AIFI_ASB, [1024, 8] (args含义与 AIFI_BlockSparse 一致: cm=1024, num_heads=8)
- **仓库注释中的文献线索。** 方案二 ASB: 块锚点双向状态空间桥接 (主位置2 + 配套位置4, 灵感: MambaVision CVPR 2025)

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_ASB", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-ASB.yaml#L47) |

**实现入口与构造签名**

- [AIFI_ASB](../ultralytics/nn/extra_modules/aifi_asb.py#L48) · `AIFI_ASB(c1, cm=1024, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False, ssm_dim=64, anchor_grid=5)` · `forward` 由本类实现。

#### YAML-005

**AIFI-ASConvFFN** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-ASConvFFN.yaml)

- **设计与用途。** 稀疏注意力保持原样，在 FFN 的隐藏通道并联 3×1 和 1×3 深度卷积，各由零初始化门控制。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** - FFN 隐层 GELU 后插入 3x1(垂直) + 1x3(水平) 深度卷积, 逐通道零初始化门控 / - BlockSparse 1x4 条带块缺失的垂直耦合由 3x1 确定性补齐, 感受野<=3, 零全局混合 / - 参数增量 ~8.2K; step-0 前向与 AIFI_BlockSparse 逐位相等 / AIFI 变体: AIFI_ASConvFFN, [1024, 8] (args含义与 AIFI_BlockSparse 一致: cm=1024, num_heads=8)
- **仓库注释中的文献线索。** 方案一 AS-ConvFFN: 各向异性条带互补卷积FFN (主位置5 + 配套位置4, 灵感: PKINet CVPR 2024)

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_ASConvFFN", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-ASConvFFN.yaml#L26) |

**实现入口与构造签名**

- [AIFI_ASConvFFN](../ultralytics/nn/extra_modules/aifi_as_conv_ffn.py#L60) · `AIFI_ASConvFFN(c1, cm=1024, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-006

**AIFI-BA** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BA.yaml)

- **设计与用途。** 从 P5 估计能量和场景温度，训练时以 Gumbel 扰动选择低能量 K/V，验证时确定性选择；所有 Q 共享同一组候选。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** AIFI replaced with AIFI_BA (Boltzmann Attention-Sampling AIFI) / AIFI_BA: Energy-based token scoring + Boltzmann sampling + Sparse attention / - Energy Estimator: E_i = ConvNet(X), low-energy = salient small objects / - Adaptive Temperature: τ = MLP(GAP(X)) ∈ [0.2, 1.2]
- **仓库注释中的文献线索。** Based on "Boltzmann Attention Sampling for Image Analysis with Small Objects" (CVPR 2025).

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BA", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BA.yaml#L37) |

**实现入口与构造签名**

- [AIFI_BA](../ultralytics/nn/extra_modules/aifi_boltzmann.py#L35) · `AIFI_BA(c1, cm=2048, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False, top_k_ratio=0.35, tau_min=0.2, tau_max=1.2)` · `_reset_parameters`, `forward` 由本类实现。

#### YAML-007

**AIFI-BinaryAttention** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BinaryAttention.yaml)

- **设计与用途。** 只把每个头的 Q/K 二值化后打分，V 保留浮点；位置编码只用于 Q/K，仍做全局 softmax。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **源码中的文献线索。** CVPR 2026. https://github.com/EdwardChasel/BinaryAttention

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BinaryAttention", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BinaryAttention.yaml#L45) |

**实现入口与构造签名**

- [AIFI_BinaryAttention](../ultralytics/nn/extra_modules/aifi_binary_attention.py#L70) · `AIFI_BinaryAttention(c1, cm=2048, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-008

**AIFI-BlockSparse-P2Proposal32** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse-P2Proposal32.yaml)

- **设计与用途。** 冠军 AIFI + 解码器 P2 独立提议一次性组合（对齐 9.3 的 -Decoder-P2Proposal32 单变量版）：解码器输入额外拼接 stride-4 的 32 个 P2 提议槽（args 尾部 32, 96），解码层索引保持原样。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** BlockSparse with independent P2 proposals. Decoder layers retain their original indices.
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse-P2Proposal32.yaml#L19) |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23, 2], 1, "RTDETRDecoderP2Proposal", ["nc", 256, 300, 4, 8, 3, 32, 96]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse-P2Proposal32.yaml#L37) |

**实现入口与构造签名**

- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。
- [RTDETRDecoderP2Proposal](../ultralytics/nn/extra_modules/decoder_p2_proposal.py#L17) · `RTDETRDecoderP2Proposal(nc, ch, hd, nq, ndp, nh, ndl, p2_queries=32, p2_dim=96)` · `forward` 由本类实现。

#### YAML-009

**AIFI-BlockSparse-P2ProposalV2** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse-P2ProposalV2.yaml)

- **设计与用途。** **P2Proposal 修复版（V2）**：hd 恒 256、绝不把 25,600 个 P2 点全量推进 enc_output/enc_score_head；P2 稀疏前景采样池（stride-4、top 25% 活跃区）经 P2SparseDeformAttn 进入**每层**解码器的可变形采样池；仅 top-96 小目标/前景匹配 query 允许采样 P2；P2 3×3 局部峰值 NMS + 对 F3–F5 top-300 做 IoU>0.65 跨尺度去重，保证 P2 提议槽瞄准漏检小目标；ground_loss_weight=0.0 保持零附加损失。args：[nc, hd=256, nq=300, ndp=4, nh=8, ndl=3, p2_queries=32, p2_dim=128, p2_route=96, p2_fg_ratio=0.25, dedup_iou=0.65, ground_loss_weight=0.0]。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** Repaired P2Proposal (V2): BlockSparse + hd=256 + P2 sparse foreground sampling pool / + query-level small-object routing + cross-scale deduplicated P2 proposals. / Key fixes over P2Proposal32 (V1): / 1. Keeps hd=256 and never pushes all 25,600 P2 points into enc_output / enc_score_head.
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse-P2ProposalV2.yaml#L35) |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23, 2], 1, "RTDETRDecoderP2ProposalV2", ["nc", 256, 300, 4, 8, 3, 32, 128, 96, 0.25, 0.65, 0.0]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse-P2ProposalV2.yaml#L53) |

**实现入口与构造签名**

- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。
- [RTDETRDecoderP2ProposalV2](../ultralytics/nn/extra_modules/decoder_p2_proposal_v2.py#L260) · `RTDETRDecoderP2ProposalV2(nc, ch, hd=256, nq=300, ndp=4, nh=8, ndl=3, p2_queries=32, p2_dim=128, p2_route_queries=96, p2_fg_ratio=0.25, dedup_iou=0.65, ground_loss_weight=0.0)` · `forward` 由本类实现。

#### YAML-010

**AIFI-BlockSparse-P5x512** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse-P5x512.yaml)

- **设计与用途。** 与 V1 同 token，唯一改动是 P5 stage 通道 384→512 加宽（backbone 层 7/8 与 P5 input_proj 输入随之变化）后再进块稀疏 AIFI——"宽度×稀疏注意力"组合拳（位置 8 层数/宽度维度）。
- **改动范围。** 骨干、模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** P5: 512->256 (input_proj.2)
- **源码中的文献线索。** (FLatten: Vision Transformer using Focused Linear Attention, ICCV 2023) / CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors.

**骨干层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L7 `[-1, 1, "Conv", [384, 3, 2]]` | L7 `[-1, 1, "Conv", [512, 3, 2]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse-P5x512.yaml#L39) |
| L8 `[-1, 3, "C2f_DSAWACGA_v5", [384]]` | L8 `[-1, 3, "C2f_DSAWACGA_v5", [512]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse-P5x512.yaml#L40) |

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse-P5x512.yaml#L45) |

**实现入口与构造签名**

- [Conv](../ultralytics/nn/extra_modules/SFSConv.py#L18) · `Conv(c1, c2, k=1, s=1, p=None, g=1, d=1, act=True)` · `forward` 由本类实现。
- [Conv](../ultralytics/nn/extra_modules/mhafyolo.py#L15) · `Conv(in_channels, out_channels, kernel_size=1, stride=1, groups=1, bias=False)` · `forward` 由本类实现。
- [Conv](../ultralytics/nn/modules/conv.py#L23) · `Conv(c1, c2, k=1, s=1, p=None, g=1, d=1, act=True)` · `forward` 由本类实现。
- [C2f_DSAWACGA_v5](../ultralytics/nn/extra_modules/dsawacga_v5.py#L281) · `C2f_DSAWACGA_v5(c1, c2, n=1, shortcut=False, g=1, e=0.5)`
- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-011

**AIFI-BlockSparse-Pola** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse-Pola.yaml)

- **设计与用途。** 在原版 BlockSparse 的块支持集内加零初始化的逐头极性修正：保留带符号 logits，用 ∣Q∣·∣K∣ 总质量与带符号点积之差估计正负抵消量，除以 (总质量+1) 后经 tanh 有界增益加回；可见集合与单次 softmax 不变。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** Original BlockSparse with a zero-initialized polarity score correction at layer 10.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparsePola", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse-Pola.yaml#L46) |

**实现入口与构造签名**

- [AIFI_BlockSparsePola](../ultralytics/nn/extra_modules/aifi_block_sparse_pola.py#L69) · `AIFI_BlockSparsePola(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)`

#### YAML-012

**AIFI-BlockSparse-SLGM** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse-SLGM.yaml)

- **设计与用途。** 保持 BlockSparse 的掩码和位置路径，在可见键内按加权 Q/K 邻域统计估计并归一化距离，以距离项修正 logits；配置最大强度 0.25、30 轮渐增。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** OPTIONAL AIFI-only route: V1 + SLGM, not the Decoder/loss experiment baseline. / Args: [FFN, heads, block_size, topk, eta_max, warmup_epochs, shrinkage, eps]. / Preserves V1's raw routing, dense mask and position/residual conventions.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparseSLGM", [1024, 8, 4, 4, 0.25, 30, 0.1, 1e-06]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse-SLGM.yaml#L19) |

**实现入口与构造签名**

- [AIFI_BlockSparseSLGM](../ultralytics/nn/extra_modules/aifi_slgm.py#L101) · `AIFI_BlockSparseSLGM(c1, cm=2048, num_heads=8, block_size=4, topk=4, eta_max=0.25, warmup_epochs=30, shrinkage=0.1, eps=1e-06, dropout=0.0, act=None, normalize_before=False)` · `forward` 由本类实现。

#### YAML-013

**AIFI-BlockSparse** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse.yaml)

- **设计与用途。** YAML 与 B 只差第 10 层。P5 按栅格展开，每 4 个连续 token 为一块，以块均值点积给各头共用路由，保留 top-4 和自身块。每个 query 通常可读 16–20 个键；实现仍先算全矩阵再遮蔽。这里的位置编码还随输入进入 V 和残差流。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **论文依据。** [Block-Sparse Global Attention for Efficient Multi-View Geometry Transformers（CVPR 2026）](https://openaccess.thecvf.com/content/CVPR2026/papers/Wang_Block-Sparse_Global_Attention_for_Efficient_Multi-View_Geometry_Transformers_CVPR_2026_paper.pdf)

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparse.yaml#L45) |

**实现入口与构造签名**

- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-014

**AIFI-BlockSparseQHGate** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseQHGate.yaml)

- **设计与用途。** 保留原版稀疏路由和位置约定，在输出投影前对每个 query 的各头输出乘 2*sigmoid 门，初值为 1。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparseQHGate", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseQHGate.yaml#L45) |

**实现入口与构造签名**

- [AIFI_BlockSparseQHGate](../ultralytics/nn/extra_modules/aifi_qhgate.py#L53) · `AIFI_BlockSparseQHGate(c1, cm=1024, num_heads=8, block_size=4, topk=4, **kwargs)` · `forward` 由本类实现。

#### YAML-015

**AIFI-BlockSparseV10** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV10.yaml)

- **设计与用途。** V10 = V9 + V8：再叠加路由自蒸馏（训练-only，经 tasks.py 收集 KL aux loss），推理等价 V9；全系列在 V1 基础上做"加法最小化"的收敛点。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparseV10", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV10.yaml#L45) |

**实现入口与构造签名**

- [AIFI_BlockSparseV10](../ultralytics/nn/extra_modules/aifi_block_sparse_v10.py#L167) · `AIFI_BlockSparseV10(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False, distill_tau=1.0)` · `forward` 由本类实现。

#### YAML-016

**AIFI-BlockSparseV11** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV11.yaml)

- **设计与用途。** P5 保留原版 BlockSparse，P4 增设 gather 版稀疏 AIFI。P4 每块保留自身及最多 8 个其它块，再进入后续融合。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 17 层。
- **YAML 补充说明。** Dual-scale AIFI: BlockSparse at P5 (V1, unchanged) + BlockSparseV11 at P4. / Rationale: dense AIFI is affordable only at P5 (400 tokens). P4 has 1600 / tokens, so a dense mixer costs 16x more attention pairs. V11's compact / gather attention (topk=8 -> 9 blocks incl self per query, ~2.25% density)
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV11.yaml#L31) |
| — | L14 `[-1, 1, "AIFI_BlockSparseV11", [1024, 8, 4, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV11.yaml#L35) |
| L17 `[[2, 4, 16], 1, "CCFFP2V7", [256, 128]]` | L18 `[[2, 4, 17], 1, "CCFFP2V7", [256, 128]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV11.yaml#L39) |
| L19 `[[-1, 16], 1, "Concat", [1]]` | L20 `[[-1, 17], 1, "Concat", [1]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV11.yaml#L41) |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L25 `[[18, 21, 24], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV11.yaml#L46) |

**实现入口与构造签名**

- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。
- [AIFI_BlockSparseV11](../ultralytics/nn/extra_modules/aifi_block_sparse_v11.py#L124) · `AIFI_BlockSparseV11(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-017

**AIFI-BlockSparseV12** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV12.yaml)

- **设计与用途。** 将固定 top-4 换成按块相似度 softmax 的累计概率选择，使用温度、最小/最大块数和强制自身块；用 gather 计算选中 K/V。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparseV12", [1024, 8, 4, 0.9, 0.95, 12, 2.0]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV12.yaml#L45) |

**实现入口与构造签名**

- [AIFI_BlockSparseV12](../ultralytics/nn/extra_modules/aifi_block_sparse_v12.py#L153) · `AIFI_BlockSparseV12(c1, cm=2048, num_heads=8, block_size=4, tau=0.9, rho=0.95, cap=12, route_temp=2.0, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-018

**AIFI-BlockSparseV13** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV13.yaml)

- **设计与用途。** 纯几何单变量消融：2x2 空间方块替代 1x4 条带（V2 失败未隔离几何因素，V13 只动块划分，块数/密度/路由/共享 mask 全同 V1）；gather 实现，可用于 P4。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparseV13", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV13.yaml#L45) |

**实现入口与构造签名**

- [AIFI_BlockSparseV13](../ultralytics/nn/extra_modules/aifi_block_sparse_v13.py#L152) · `AIFI_BlockSparseV13(c1, cm=2048, num_heads=8, block_size=2, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-019

**AIFI-BlockSparseV14** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV14.yaml)

- **设计与用途。** 沿用 V12 的 CDF 自适应选择参数，但改回与原版相同的全矩阵打分加掩码路径。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparseV14", [1024, 8, 4, 0.9, 0.95, 12, 2.0]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV14.yaml#L45) |

**实现入口与构造签名**

- [AIFI_BlockSparseV14](../ultralytics/nn/extra_modules/aifi_block_sparse_v14.py#L126) · `AIFI_BlockSparseV14(c1, cm=2048, num_heads=8, block_size=4, tau=0.9, rho=0.95, cap=12, route_temp=2.0, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-020

**AIFI-BlockSparseV15** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV15.yaml)

- **设计与用途。** 保留稠密掩码、每块 4 token 和共享路由，把 1×4 条带换成 2×2 空间块。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparseV15", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV15.yaml#L45) |

**实现入口与构造签名**

- [AIFI_BlockSparseV15](../ultralytics/nn/extra_modules/aifi_block_sparse_v15.py#L123) · `AIFI_BlockSparseV15(c1, cm=2048, num_heads=8, block_size=2, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-021

**AIFI-BlockSparseV16** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV16.yaml)

- **设计与用途。** 在原版 P5 块稀疏全局支路旁并联 7×7 窗口的级联组注意力，局部分支输出乘逐通道 gamma。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / CVPR 2023 (CascadedGroupAttention / LocalWindowAttention, as used by DCI-DETR).

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparseV16", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV16.yaml#L45) |

**实现入口与构造签名**

- [AIFI_BlockSparseV16](../ultralytics/nn/extra_modules/aifi_block_sparse_v16.py#L151) · `AIFI_BlockSparseV16(c1, cm=2048, num_heads=8, block_size=4, topk=4, window_resolution=7, num_heads_local=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-022

**AIFI-BlockSparseV17** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV17.yaml)

- **设计与用途。** 去掉 V16 的外层零门，只保留局部投影末端零 BN；先局部窗口更新，再用更新后的 P5 特征执行全局块路由。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / CVPR 2023 (as used by DCI-DETR's "AIFI-C").

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparseV17", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV17.yaml#L45) |

**实现入口与构造签名**

- [AIFI_BlockSparseV17](../ultralytics/nn/extra_modules/aifi_block_sparse_v17.py#L34) · `AIFI_BlockSparseV17(c1, cm=2048, num_heads=8, block_size=4, topk=4, window_resolution=7, num_heads_local=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-023

**AIFI-BlockSparseV18** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV18.yaml)

- **设计与用途。** 原版 P5 自注意力之外，让 P5 查询经块路由从 P4 读 K/V；共享注意力投影，零初始化单门控制跨尺度增量。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **源码中的文献线索。** MuViT: Multi-Resolution Vision Transformers (CVPR 2026) - cross-scale / SeerAttention (ICLR 2025) / NSA (2025) - learned block routing. / Block-Sparse Global Attention (CVPR 2026) - the V1 baseline.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[[6, -1], 1, "AIFI_BlockSparseV18", [256, 1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV18.yaml#L45) |

**实现入口与构造签名**

- [AIFI_BlockSparseV18](../ultralytics/nn/extra_modules/aifi_block_sparse_v18.py#L46) · `AIFI_BlockSparseV18(in_channels, embed_dim=256, cm=1024, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-024

**AIFI-BlockSparseV19** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV19.yaml)

- **设计与用途。** 给块均值路由增加恒等初始化的共享线性变换，用路由分数偏置与辅助负载均衡项引导选块；默认固定预算。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparseV19", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV19.yaml#L45) |

**实现入口与构造签名**

- [AIFI_BlockSparseV19](../ultralytics/nn/extra_modules/aifi_block_sparse_v19.py#L181) · `AIFI_BlockSparseV19(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False, anneal_steps=0, k_start=None)` · `forward` 由本类实现。

#### YAML-025

**AIFI-BlockSparseV2** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV2.yaml)

- **设计与用途。** 将 P5 的 1×4 条带分块换为 4×4 空间块；各头用投影后的 Q/K 独立选块，仍保证自身块可见。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **源码中的文献线索。** 3. Routing based on projected Q/K (not raw input features). Routing now

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparseV2", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV2.yaml#L45) |

**实现入口与构造签名**

- [AIFI_BlockSparseV2](../ultralytics/nn/extra_modules/aifi_block_sparse_v2.py#L201) · `AIFI_BlockSparseV2(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-026

**AIFI-BlockSparseV3** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV3.yaml)

- **设计与用途。** 在空间分块上组合逐头 Q/K 路由与归一化、路由权重偏置、无位置编码的 V、DWConv 局部分支和零初始化输出门。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** + AIFI_BlockSparseV3 (per-head routing + DWConv local + zero-init gate) / V3 improvements over V2: / 1. Per-head routing: each head selects its own top-k key blocks / 2. Separate Q/K/V (pos only on Q/K, DETR convention)

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparseV3", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV3.yaml#L37) |

**实现入口与构造签名**

- [AIFI_BlockSparseV3](../ultralytics/nn/extra_modules/aifi_block_sparse_v3.py#L266) · `AIFI_BlockSparseV3(c1, cm=2048, num_heads=8, block_size=4, topk=4, local_window=3, dropout=0.0, dw_kernel_size=3, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-027

**AIFI-BlockSparseV4** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV4.yaml)

- **设计与用途。** 保留 1×4 分块和每头 top-4 + 自身块的预算，将所有头共用的输入均值路由改成每个头从投影 Q/K 单独选块。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** + AIFI_BlockSparseV4 (V1 framework + per-head routing via projected Q/K) / V4 design philosophy: / Keep V1's proven 1D block structure and ~5% density. / Fix only V1's identified weakness (all heads share same routing mask).

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparseV4", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV4.yaml#L32) |

**实现入口与构造签名**

- [AIFI_BlockSparseV4](../ultralytics/nn/extra_modules/aifi_block_sparse_v4.py#L127) · `AIFI_BlockSparseV4(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-028

**AIFI-BlockSparseV5** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV5.yaml)

- **设计与用途。** 只在原版路由中对块均值向量做 L2 归一化并乘逐维缩放；仍使用共享掩码，token 注意力的 softmax 不改。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** AIFI: BlockSparseV5 = V1 + QK-Norm stabilized routing / V5 vs V1: Only routing changes (2 lines). Actual attention is identical. / V1 routing: block_logits = q_blk @ k_blk.T * scale / V5 routing: block_logits = normalize(q_blk)*q_scale @ normalize(k_blk)*k_scale.T * scale

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparseV5", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV5.yaml#L30) |

**实现入口与构造签名**

- [AIFI_BlockSparseV5](../ultralytics/nn/extra_modules/aifi_block_sparse_v5.py#L109) · `AIFI_BlockSparseV5(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-029

**AIFI-BlockSparseV6** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV6.yaml)

- **设计与用途。** 将每块的路由描述子由均值改为 [均值, 标准差]，保持共享 top-k 和 token 注意力不变。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **源码中的文献线索。** V6 fix (inspired by COBS, arXiv:2607.09052): augment each block descriptor

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparseV6", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV6.yaml#L45) |

**实现入口与构造签名**

- [AIFI_BlockSparseV6](../ultralytics/nn/extra_modules/aifi_block_sparse_v6.py#L118) · `AIFI_BlockSparseV6(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-030

**AIFI-BlockSparseV7** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV7.yaml)

- **设计与用途。** 保留选中块的原版注意力，增加对全图块均值 K/V 的粗粒度注意力；共用投影，由单个零初始化标量注入。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **源码中的文献线索。** V7 = V1 + coarse compressed branch (NSA-style, arXiv:2502.11089).

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparseV7", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV7.yaml#L45) |

**实现入口与构造签名**

- [AIFI_BlockSparseV7](../ultralytics/nn/extra_modules/aifi_block_sparse_v7.py#L125) · `AIFI_BlockSparseV7(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-031

**AIFI-BlockSparseV8** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV8.yaml)

- **设计与用途。** 推理沿用原版掩码；训练时把同层稠密注意力汇总成分块软目标，用 KL 约束稀疏路由。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **源码中的文献线索。** V8 = V1 + routing self-distillation (SeerAttention-inspired, training-only).

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparseV8", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV8.yaml#L45) |

**实现入口与构造签名**

- [AIFI_BlockSparseV8](../ultralytics/nn/extra_modules/aifi_block_sparse_v8.py#L154) · `AIFI_BlockSparseV8(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False, distill_tau=1.0)` · `forward` 由本类实现。

#### YAML-032

**AIFI-BlockSparseV9** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV9.yaml)

- **设计与用途。** 把 V6 的均值+标准差路由和 V7 的全图块均值压缩支路组合；当前 V9 实现未引入 V8 的 KL。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **源码中的文献线索。** for routing (COBS-inspired, arXiv:2607.09052). / - V7 component: zero-init-gated coarse compressed branch (NSA-inspired, / arXiv:2502.11089) that guarantees global coverage on top of top-k

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparseV9", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-BlockSparseV9.yaml#L45) |

**实现入口与构造签名**

- [AIFI_BlockSparseV9](../ultralytics/nn/extra_modules/aifi_block_sparse_v9.py#L122) · `AIFI_BlockSparseV9(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-033

**AIFI-C** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-C.yaml)

- **设计与用途。** DCI-DETR 同款 AIFI-C：EfficientViT 级联组注意力 + 7x7 局部窗口（args cm=1024, 4 头），用分组级联替代全局 MHSA。未训练（机制菜单参考）。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **源码中的文献线索。** AIFI-C: RT-DETR AIFI replacement based on EfficientViT Cascaded Group Attention / CVPR 2023 (CascadedGroupAttention / LocalWindowAttention).

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "TransformerEncoderLayer_LocalWindowAttention", [1024, 4]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-C.yaml#L45) |

**实现入口与构造签名**

- [TransformerEncoderLayer_LocalWindowAttention](../ultralytics/nn/extra_modules/aifi_c.py#L215) · `TransformerEncoderLayer_LocalWindowAttention(c1, cm=2048, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。
- [TransformerEncoderLayer_LocalWindowAttention](../ultralytics/nn/extra_modules/transformer.py#L226) · `TransformerEncoderLayer_LocalWindowAttention(c1, cm=2048, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-034

**AIFI-CBKFFN** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-CBKFFN.yaml)

- **设计与用途。** 跨块边界桥接 KAN FFN（KAN or MLP, ICLR 2025）：跨块边界桥接组（BBG）+ 分组切比雪夫 KAN 分支（低秩投影 + 边界桥接，原 MLP 保留），KAN 分支输出零初始化门控；+29.5 万参数的大容量版本。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** AIFI 变体: AIFI_CBKFFN, [1024, 8] (args含义与 AIFI_BlockSparse 一致: cm=1024, num_heads=8)
- **仓库注释中的文献线索。** 方案三 CBK-FFN: 跨块边界桥接切比雪夫KAN前馈 (主位置5 + 配套位置4, 灵感: KAN or MLP ICLR 2025)

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_CBKFFN", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-CBKFFN.yaml#L47) |

**实现入口与构造签名**

- [AIFI_CBKFFN](../ultralytics/nn/extra_modules/aifi_cbk_ffn.py#L122) · `AIFI_CBKFFN(c1, cm=1024, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False, cheb_dim=64, cheb_groups=4)` · `forward` 由本类实现。

#### YAML-035

**AIFI-CoPEBS** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-CoPEBS.yaml)

- **设计与用途。** 按可能匹配的 CoPEBS 配置：固定 2D 位置编码外，叠加内容门控沿栅格累积的语义位置，再送入原版 BlockSparse 路由。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** CoPE-BS 方案一: 内容条件化语义位置(主2-PE构造+配套4, CoPE ICLR2025); K=16语义锚, 零门控, +8.7K, step-0等价冠军
- **仓库注释中的文献线索。** CoPE-BS 方案一: 内容条件化语义位置(主2-PE构造+配套4, CoPE ICLR2025); K=16语义锚, 零门控, +8.7K, step-0等价冠军

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_CoPEBS", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-CoPEBS.yaml#L46) |

**实现入口与构造签名**

- [AIFI_CoPEBS](../ultralytics/nn/extra_modules/aifi_cope_bs.py#L49) · `AIFI_CoPEBS(c1, cm=1024, num_heads=8, block_size=4, topk=4, K=16, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-036

**AIFI-CoupledGraph** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-CoupledGraph.yaml)

- **设计与用途。** 第 10 层先跑原生 P5 AIFI，再把 P3 与编码后 P5 各卷到 64 通道图变量上做 4 步耦合图展开（外观加权 restriction/prolongation，LaplNet 启发），输出精修 P3 与编码 P5 两条流，精修 P3 接原 CCFFP2V7；两个输出选择器只做路由。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 18 层。
- **YAML 补充说明。** FSV7 + P3/P5 coupled graph refinement after native P5 attention. / AIFI_CoupledGraph args: [FFN width, heads, graph width, unfolding steps]. / Both output selectors are routing only, in order [encoded P5, refined P3].

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[[4, 9], 1, "AIFI_CoupledGraph", [1024, 8, 64, 4]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-CoupledGraph.yaml#L22) |
| — | L11 `[10, 1, "GetIndexOutput", [1]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-CoupledGraph.yaml#L23) |
| — | L12 `[10, 1, "GetIndexOutput", [0]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-CoupledGraph.yaml#L24) |
| L17 `[[2, 4, 16], 1, "CCFFP2V7", [256, 128]]` | L19 `[[2, 11, 18], 1, "CCFFP2V7", [256, 128]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-CoupledGraph.yaml#L33) |
| L19 `[[-1, 16], 1, "Concat", [1]]` | L21 `[[-1, 18], 1, "Concat", [1]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-CoupledGraph.yaml#L36) |
| L22 `[[-1, 11], 1, "Concat", [1]]` | L24 `[[-1, 13], 1, "Concat", [1]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-CoupledGraph.yaml#L40) |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L26 `[[19, 22, 25], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-CoupledGraph.yaml#L43) |

**实现入口与构造签名**

- [AIFI_CoupledGraph](../ultralytics/nn/extra_modules/aifi_coupled_graph.py#L17) · `AIFI_CoupledGraph(channels, cm=1024, num_heads=8, graph_width=64, steps=4)` · `forward` 由本类实现。
- [GetIndexOutput](../ultralytics/nn/extra_modules/CTrans.py#L379) · `GetIndexOutput(index)` · `forward` 由本类实现。

#### YAML-037

**AIFI-CPAFFN** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-CPAFFN.yaml)

- **设计与用途。** 保留原版注意力，在 FFN 的 GELU 等原激活之外，增加逐通道分段线性修正及零门。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** - FFN 激活替换为 GELU(h) + gamma ⊙ PWL(h); PWL 为固定网格软三角基 / relu(1-&#124;h-g_k&#124;) 与逐通道系数 theta 的加权和, 全静态稠密算子, TensorRT 零插件 / 本方案不投影不桥接, 参数增量 ~10.2K, 针对 VisDrone 小数据的容量校准版 / - gamma 零初始化 => step-0 前向与 AIFI_BlockSparse 逐位相等
- **仓库注释中的文献线索。** 方案三 CPA-FFN: 逐通道分段自适应激活FFN (主位置5 + 配套位置4, 灵感: KAN or MLP ICLR 2025) / - 与已有 AIFI_CBKFFN(同灵感, 低秩投影+边界桥接, +29.5万参数) 互为容量对照:

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_CPAFFN", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-CPAFFN.yaml#L29) |

**实现入口与构造签名**

- [AIFI_CPAFFN](../ultralytics/nn/extra_modules/aifi_cpa_ffn.py#L79) · `AIFI_CPAFFN(c1, cm=1024, num_heads=8, block_size=4, topk=4, n_knots=9, span=4.0, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-038

**AIFI-DeformableDetail** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DeformableDetail.yaml)

- **设计与用途。** f3 融合后细节救援：AIFI 保持原样，在 CCFFP2V7 输出 f3 之后挂细节读取——每个 f3（stride-8）位置按 P5 条件预测偏移，从原始 P2（stride-4）读取细节做零门控残差回注；P2 的全分辨率证据在 SPDConv 下采样损掉之后被二次找回。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 17 层。
- **YAML 补充说明。** FSV7 with original P5 BlockSparse AIFI and a post-fusion detail readout on f3. / [fused f3, raw P2, encoded P5], args [width, heads, max offset in P2 cells].
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DeformableDetail.yaml#L19) |
| — | L24 `[[17, 2, 10], 1, "AIFI_DeformableDetail", [64, 4, 2.0]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DeformableDetail.yaml#L37) |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L25 `[[24, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DeformableDetail.yaml#L38) |

**实现入口与构造签名**

- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。
- [AIFI_DeformableDetail](../ultralytics/nn/extra_modules/aifi_deformable_detail.py#L12) · `AIFI_DeformableDetail(channels, width=64, heads=4, max_offset=2.0)` · `forward` 由本类实现。

#### YAML-039

**AIFI-DFA** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DFA.yaml)

- **设计与用途。** 用低频和高频两路亲和注意力替代单一全局注意力，以学习门混合两路输出。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **源码中的文献线索。** CVPR 2026. https://github.com/yay97/DFA

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_DFA", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DFA.yaml#L45) |

**实现入口与构造签名**

- [AIFI_DFA](../ultralytics/nn/extra_modules/aifi_dfa.py#L69) · `AIFI_DFA(c1, cm=2048, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-040

**AIFI-DGMB** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DGMB.yaml)

- **设计与用途。** 在原版 BlockSparse 前后加记忆桥：先从可学习记忆读出，再用按块顺序的 delta 更新构建状态并回写，读和输出各有独立零门。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** AIFI 变体: AIFI_DGMB, [1024, 8] (args含义与 AIFI_BlockSparse 一致: cm=1024, num_heads=8)
- **仓库注释中的文献线索。** 方案一 DGMB: 门控增量式记忆桥接 (主位置2 + 配套位置4, 灵感: Gated DeltaNet ICLR 2025)

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_DGMB", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DGMB.yaml#L47) |

**实现入口与构造签名**

- [AIFI_DGMB](../ultralytics/nn/extra_modules/aifi_dgmb.py#L19) · `AIFI_DGMB(c1, cm=1024, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False, mem_slots=16)` · `forward` 由本类实现。

#### YAML-041

**AIFI-DHCFFN** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DHCFFN.yaml)

- **设计与用途。** 在原 FFN 增加低秩可变形分支；同一 1×4 条带块共享 3×3 的采样偏移，通过零初始化 a2 注入。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** DHC-FFN 方案三: 块对齐可变形+超连接完整形态(主5+配套4+6, 双锚点); 偏移绑定1x4条带块(100块共享), a2零初始化, +41K参数, step-0等价冠军
- **源码中的文献线索。** 双锚点: Hyper-Connections (ICLR 2025, 框架) x DCNv4 (CVPR 2024, 机制)。

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_DHCFFN", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DHCFFN.yaml#L46) |

**实现入口与构造签名**

- [AIFI_DHCFFN](../ultralytics/nn/extra_modules/aifi_dhc_ffn.py#L120) · `AIFI_DHCFFN(c1, cm=1024, num_heads=8, block_size=4, topk=4, d=64, rho=1.5, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-042

**AIFI-DiffAttn** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DiffAttn.yaml)

- **设计与用途。** 把两路全精度 softmax 注意力按每头学习系数相减（初值 0.2），共用浮点 V，V 不含位置编码。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **仓库注释中的文献线索。** 10 Differential Attention AIFI (ICLR 2025)

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_DiffAttn", [1024, 8, 0.2]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DiffAttn.yaml#L45) |

**实现入口与构造签名**

- [AIFI_DiffAttn](../ultralytics/nn/extra_modules/aifi_differential.py#L119) · `AIFI_DiffAttn(c1, cm=2048, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False, lambda_init=0.2)` · `forward` 由本类实现。

#### YAML-043

**AIFI-DiffAttnv2** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DiffAttnv2.yaml)

- **设计与用途。** 唯一改动：第三参数 0.2→0.0（dropout 关闭；lambda_init 保持默认 0.2）——对 DiffAttn 的单参数修正消融。已训：中止。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **源码中的文献线索。** Differential Transformer (ICLR 2025, arXiv:2410.05258) / Official code: https://github.com/microsoft/unilm (diff-transformer)

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_DiffAttn", [1024, 8, 0.0]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DiffAttnv2.yaml#L45) |

**实现入口与构造签名**

- [AIFI_DiffAttn](../ultralytics/nn/extra_modules/aifi_differential.py#L119) · `AIFI_DiffAttn(c1, cm=2048, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False, lambda_init=0.2)` · `forward` 由本类实现。

#### YAML-044

**AIFI-DirectionalRelation** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DirectionalRelation.yaml)

- **设计与用途。** 读取第 6 层 P4 与投影 P5：每方向的 4 通道 P4 对比特征经 Q/K 相似度生成有界关系分（每头上限 2.0、初始偏置 0.25），逐头加到稠密 P5 logits 上（StructSA + QUEST 思路）。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** P4 directional relations calibrate dense P5 AIFI logits (StructSA + QUEST principles). / Arguments are [ffn_width, heads, relation_width_per_direction, max_logit_bias, initial_logit_bias]. / Set max_logit_bias to 0 for the native AIFI control.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[[6, -1], 1, "AIFI_DirectionalRelation", [1024, 8, 4, 2.0, 0.25]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DirectionalRelation.yaml#L49) |

**实现入口与构造签名**

- [AIFI_DirectionalRelation](../ultralytics/nn/extra_modules/aifi_directional_relation.py#L19) · `AIFI_DirectionalRelation(channels, cm=1024, num_heads=8, relation_width=4, max_logit_bias=2.0, initial_logit_bias=0.25)` · `forward` 由本类实现。

#### YAML-045

**AIFI-DTSBS** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DTSBS.yaml)

- **设计与用途。** 掩码和 softmax 不变，在值侧对每个被选中的 token 乘一个内容参与度，零门使初值为 1。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **仓库注释中的文献线索。** DTS-BS 方案三: 键值参与度门控(主2-KV参与度+配套4, DHVT TPAMI2025); 逐token值侧门 s∈(0,2), 零门控, +4.1K, step-0等价冠军

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_DTSBS", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DTSBS.yaml#L46) |

**实现入口与构造签名**

- [AIFI_DTSBS](../ultralytics/nn/extra_modules/aifi_dts_bs.py#L104) · `AIFI_DTSBS(c1, cm=1024, num_heads=8, block_size=4, topk=4, gate_dim=16, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-046

**AIFI-DualAxisEntmax** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DualAxisEntmax.yaml)

- **设计与用途。** 第 10 层换成行/列双轴竞争注意力：α=1.5 精确 entmax 产生精确零支持，配自适应 logit scale（CoMatch 双 softmax 与 ICLR 2026 稀疏注意力思路的适配）。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** P5 dual-axis competitive entmax (layer 10). See aifi_dual_axis_entmax.py.
- **仓库注释中的文献线索。** CoMatch, ICCV 2025: column competition adapted from dual-softmax matching. / Long-Context Generalization with Sparse Attention, ICLR 2026: adaptive logit scale and entmax.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_DualAxisEntmax", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DualAxisEntmax.yaml#L49) |

**实现入口与构造签名**

- [AIFI_DualAxisEntmax](../ultralytics/nn/extra_modules/aifi_dual_axis_entmax.py#L40) · `AIFI_DualAxisEntmax(c1, cm=1024, num_heads=8)` · `forward` 由本类实现。

#### YAML-047

**AIFI-DWSA** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DWSA.yaml)

- **设计与用途。** 第 10 层注意力换成 NLformer 去噪空间注意力（窗口 5、KV 重叠比 0.5 的空间二阶项加秩-2 修正），保留原 AIFI FFN；仅此一层变化。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** V7 variant: only layer 10 changes, to NLformer DWSA with the original AIFI FFN.
- **源码中的文献线索。** Adapted from NLformer, https://github.com/Ryann2001/NLformer_Lightweight_Denoising

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_DWSA", [1024, 8, 5, 0.5]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-DWSA.yaml#L19) |

**实现入口与构造签名**

- [AIFI_DWSA](../ultralytics/nn/extra_modules/aifi_dwsa.py#L116) · `AIFI_DWSA(c1, cm=1024, num_heads=8, window_size=5, overlap_ratio=0.5, dropout=0.0)` · `forward` 由本类实现。

#### YAML-048

**AIFI-ESSAttn** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-ESSAttn.yaml)

- **设计与用途。** ESS 自注意力多头化（URMIF 内核）：复用 AIFI 原投影权重，仅把 token 混合核换成 ESSAttn（FFN 宽默认升 2048）。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_ESSAttn", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-ESSAttn.yaml#L45) |

**实现入口与构造签名**

- [AIFI_ESSAttn](../ultralytics/nn/extra_modules/aifi_ess_attn.py#L54) · `AIFI_ESSAttn(c1, cm=2048, num_heads=8, dropout=0, act=nn.GELU(), normalize_before=False)`

#### YAML-049

**AIFI-HNSA** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-HNSA.yaml)

- **设计与用途。** P5 将 2×2 块的显著路由和局部邻域合并，另读 P4 细节。在 FPN 以 Y5 上采样引导 P4 的 4×4 块交互。两处均有粗块压缩和 ConvGRN-FFN。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 17 层。
- **YAML 补充说明。** Innovation 1 (Backbone): C2f_DSAWACGA_v5 (WaveletModulatedDSA + FocusedLinearAttention + SE + StarFFN) / Innovation 2 (Neck/CCFF): CCFFP2V7 (P2 SPDConv + DCFM + 31x31 OKNet + FCA->SCA->FGM->FreqScale) / Innovation 3 (AIFI): HNSA-AIFI (Hierarchical Native-Sparse & Cross-Scale Semantic AIFI) / + NSA Differentiable Coarse-Block Compression (ACL 2025)
- **论文依据。** [Native Sparse Attention（ACL 2025）](https://aclanthology.org/2025.acl-long.1126/) · [ConvNeXt V2（CVPR 2023）](https://openaccess.thecvf.com/content/CVPR2023/html/Woo_ConvNeXt_V2_Co-Designing_and_Scaling_ConvNets_With_Masked_Autoencoders_CVPR_2023_paper.html)

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[6, 1, "Conv", [256, 1, 1, "None", 1, 1, false]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-HNSA.yaml#L33) |
| — | L11 `[[10, 9], 1, "AIFI_HNSAP5", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-HNSA.yaml#L36) |
| L13 `[6, 1, "Conv", [256, 1, 1, "None", 1, 1, false]]` | L14 `[[13, 10], 1, "AIFI_HNSAP4", [512, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-HNSA.yaml#L41) |
| L14 `[[-2, -1], 1, "Concat", [1]]` | L15 `[[13, 14], 1, "Concat", [1]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-HNSA.yaml#L42) |
| L17 `[[2, 4, 16], 1, "CCFFP2V7", [256, 128]]` | L18 `[[2, 4, 17], 1, "CCFFP2V7", [256, 128]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-HNSA.yaml#L47) |
| L19 `[[-1, 16], 1, "Concat", [1]]` | L20 `[[-1, 17], 1, "Concat", [1]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-HNSA.yaml#L51) |
| L22 `[[-1, 11], 1, "Concat", [1]]` | L23 `[[-1, 12], 1, "Concat", [1]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-HNSA.yaml#L56) |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L25 `[[18, 21, 24], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-HNSA.yaml#L59) |

**实现入口与构造签名**

- [Conv](../ultralytics/nn/extra_modules/SFSConv.py#L18) · `Conv(c1, c2, k=1, s=1, p=None, g=1, d=1, act=True)` · `forward` 由本类实现。
- [Conv](../ultralytics/nn/extra_modules/mhafyolo.py#L15) · `Conv(in_channels, out_channels, kernel_size=1, stride=1, groups=1, bias=False)` · `forward` 由本类实现。
- [Conv](../ultralytics/nn/modules/conv.py#L23) · `Conv(c1, c2, k=1, s=1, p=None, g=1, d=1, act=True)` · `forward` 由本类实现。
- [AIFI_HNSAP5](../ultralytics/nn/extra_modules/aifi_hnsa.py#L79) · `AIFI_HNSAP5(channels, cm=1024, num_heads=8, topk=4, p4_topk=2, dropout=0.0)` · `forward` 由本类实现。
- [AIFI_HNSAP4](../ultralytics/nn/extra_modules/aifi_hnsa.py#L310) · `AIFI_HNSAP4(channels, cm=512, num_heads=8, topk=4, dropout=0.0)` · `forward` 由本类实现。

#### YAML-050

**AIFI-HOPS** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-HOPS.yaml)

- **设计与用途。** HOPS 式注意力图后处理：前景过滤 + 亲和引导弱响应增强（K=6, tau=0.2）——对注意力结果做背景滤除，再按 token 亲和度增强弱响应区域（AFM/AEM 两部分）。未训练。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** AIFI_HOPS adds foreground filtering and affinity-guided weak response enhancement.
- **源码中的文献线索。** Filtering and Affinity-Guided Enhancement. CVPR 2026.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_HOPS", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-HOPS.yaml#L21) |

**实现入口与构造签名**

- [AIFI_HOPS](../ultralytics/nn/extra_modules/aifi_hops.py#L81) · `AIFI_HOPS(c1, cm=1024, num_heads=8, K=6, tau=0.2, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-051

**AIFI-InvDet** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-InvDet.yaml)

- **设计与用途。** InvDet 式目标感知细节保留（红外小目标思路）：原 MHSA/FFN 完整不动，FFN 后挂 TARM（高通门控+低通增益）+ GCTM 残差分支，零初始化 scale（位置 4 输出分支）。未训练。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** AIFI_InvDet adds TARM/GCTM-style detail preservation with zero-init residual.
- **源码中的文献线索。** Small Target Detection. CVPR 2026.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_InvDet", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-InvDet.yaml#L21) |

**实现入口与构造签名**

- [AIFI_InvDet](../ultralytics/nn/extra_modules/aifi_invdet.py#L61) · `AIFI_InvDet(c1, cm=1024, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-052

**AIFI-LASER** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-LASER.yaml)

- **设计与用途。** 以基础版稠密 MHA 为起点，使用同一权重计算 log-sum-exp 值聚合，由逐通道零门注入相对普通聚合的修正。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** 方案一 LASER-AIFI: 对数空间值聚合(ICML 2025); 校正项零门控+256, step-0等价基线AIFI
- **源码中的文献线索。** 灵感来源: LASER: Attention with Exponential Transformation, ICML 2025 / - 论文机制(Eq.6/9): O = log(softmax(QK^T) exp(V)), 数值稳定式为

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_LASER", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-LASER.yaml#L46) |

**实现入口与构造签名**

- [AIFI_LASER](../ultralytics/nn/extra_modules/aifi_laser.py#L74) · `AIFI_LASER(c1, cm=1024, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-053

**AIFI-LeaveOneOutRidge** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-LeaveOneOutRidge.yaml)

- **设计与用途。** 第 10 层用图像条件的岭回归闭式留一预测替代注意力混合：逐头可学习 ridge（初始 0.03，界 0.005–0.25），键值投影加读出线性层，保留原 FFN（ViT³ 与 Gated KalmaNet 思路）。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_LeaveOneOutRidge", [1024, 8, 0.03]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-LeaveOneOutRidge.yaml#L45) |

**实现入口与构造签名**

- [AIFI_LeaveOneOutRidge](../ultralytics/nn/extra_modules/aifi_leave_one_out_ridge.py#L12) · `AIFI_LeaveOneOutRidge(c1, cm=1024, num_heads=8, ridge=0.03)` · `forward` 由本类实现。

#### YAML-054

**AIFI-mHCPFBSA** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-mHCPFBSA.yaml)

- **设计与用途。** 四机制组合：4 流超连接（Birkhoff 多面体 Sinkhorn 混合）、三段渐进聚焦块稀疏注意力（stage1 块 top-6 → token top-16 → top-8）、混频 2D RoPE（只进 Q/K）、统计 top-k 空间 FFN（mu+κ·σ 门）。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** Innovation 1 (Backbone): C2f_DSAWACGA_v5 (WaveletModulatedDSA + FocusedLinearAttention + SE + StarFFN) / Innovation 2 (Neck/CCFF): CCFFP2V7 (P2 SPDConv + DCFM + 31x31 OKNet + FCA->SCA->FGM->FreqScale) / Innovation 3 (AIFI): AIFI_mHCPFBSA / 3-stage progressive focus (stage1 topk=6 blocks -> token topk 16 -> token topk 8)
- **仓库注释中的文献线索。** - mHC (DeepSeek 2025 / ICLR 2025 Hyper-Connections): 4-stream Birkhoff-polytope Sinkhorn residual / - Progressive Focused Block-Sparse Attention (CVPR 2025 PFA + CVPR 2026 BlockSparse): / - Mixed-Frequency 2D RoPE (ECCV 2024 RoPE-ViT): 2D relative rotations on Q/K only / - SparkConvFFN (NeurIPS 2025 Spark Transformer): 3x3 DWConv + statistical top-k gating (cm=768)

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_mHCPFBSA", [768, 8, 3, 4]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-mHCPFBSA.yaml#L30) |

**实现入口与构造签名**

- [AIFI_mHCPFBSA](../ultralytics/nn/extra_modules/aifi_mhc_pfbs.py#L313) · `AIFI_mHCPFBSA(c1, cm=768, num_heads=8, num_stages=3, num_streams=4, block_size=4, stage1_topk=6, focus_schedule=(16, 8), active_ratio=0.3, sinkhorn_iters=10, dropout=0.0)` · `forward` 由本类实现。

#### YAML-055

**AIFI-MiTA** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-MiTA.yaml)

- **设计与用途。** 用 25 个 landmark 形成共享压缩 K/V 和每个专家的 64 个候选；每个 query 选择一个专家。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** MiTA-AIFI: Mixture-of-Top-k Attention (Wen et al. 2025) on layer-10 AIFI. / 路由(landmark top-k 可变形专家) + 压缩(landmark value 共享专家). / BlockSparse(纯路由)是唯一赢家(0.3219), AgentAttention(纯压缩)失败 -> MiTA是原则性组合. / args: [cm=1024, heads=8, num_landmarks=25, topk=64, s_routed=1]
- **源码中的文献线索。** 论文: "Mixture-of-Top-k Attention: Efficient Attention via Scalable Fast Weights" / (BUPT, NeurIPS-style 2025). https://github.com/QishuaiWen/MiTA / - MiTA 按论文分类学正是两者的原则性组合:

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_MiTA", [1024, 8, 25, 64, 1]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-MiTA.yaml#L49) |

**实现入口与构造签名**

- [AIFI_MiTA](../ultralytics/nn/extra_modules/aifi_mita.py#L115) · `AIFI_MiTA(c1, cm=2048, num_heads=8, num_landmarks=25, topk=64, s_routed=1, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-056

**AIFI-MuViT** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-MuViT.yaml)

- **设计与用途。** 对齐 P3/P4/P5 的归一化坐标并加入尺度嵌入，让 P5 查询同时读取三个尺度的 K/V，输出仍为 P5。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **源码中的文献线索。** Albert Dominguez Mantes, Gioele La Manno, Martin Weigert. CVPR 2026.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[[4, 6, 9], 1, "AIFI_MuViT", [256, 1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-MuViT.yaml#L45) |

**实现入口与构造签名**

- [AIFI_MuViT](../ultralytics/nn/extra_modules/aifi_muvit.py#L22) · `AIFI_MuViT(in_channels, embed_dim=256, cm=1024, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False, temperature=10000.0)` · `forward` 由本类实现。

#### YAML-057

**AIFI-Neighborhood** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-Neighborhood.yaml)

- **设计与用途。** 保留基础版的完整全局 MHA，旁接由门控制的 7×7 滑窗邻域注意力。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **源码中的文献线索。** Neighborhood Attention Transformer (NAT / DiNAT), CVPR 2023 / Ali Hassani et al. https://github.com/ALI1000 (NAT repo + NATTEN kernels)

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_Neighborhood", [1024, 8, 7, 1]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-Neighborhood.yaml#L45) |

**实现入口与构造签名**

- [AIFI_Neighborhood](../ultralytics/nn/extra_modules/aifi_neighborhood.py#L115) · `AIFI_Neighborhood(c1, cm=2048, num_heads=8, kernel_size=7, dilation=1, dropout=0.0, act=nn.GELU(), normalize_before=False, local_gate_init=0.0)` · `forward` 由本类实现。

#### YAML-058

**AIFI-P3Subcell** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P3Subcell.yaml)

- **设计与用途。** 第 10 层同时读第 4 层 P3 与投影 P5：每个 P5 位置对其 2×2 P3 子胞构造有符号对比、水平/垂直差分及相位交互共 9 组描述子，query 条件的联合注意力后仍输出单一 P5 图（Weber 局部对比与 SARD 结构张量思路）。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** FSV7 with query-conditioned P3 subcell evidence in the P5 encoder. / Layer 10 reads layer 4 (P3) and layer 9 (projected P5) and emits one P5 map. / At imgsz=640, each location in the 20x20 P5 grid exposes four 2x2 P3 quadrants.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[[4, 9], 1, "AIFI_P3Subcell", [1024, 8, 64]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P3Subcell.yaml#L22) |

**实现入口与构造签名**

- [AIFI_P3Subcell](../ultralytics/nn/extra_modules/aifi_p3_subcell.py#L16) · `AIFI_P3Subcell(in_channels, cm=1024, num_heads=8, detail_channels=64)` · `forward` 由本类实现。

#### YAML-059

**AIFI-P5RoutedP3** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P5RoutedP3.yaml)

- **设计与用途。** P5 对连续 4 token 的条带共享 top-4+自身路由。独立的 96 宽 4 头 P3 查询对本 P5 网格的 4×4 P3 子位置读全细节，对其他入选网格读摘要，以去均值有界残差回写 P3，供原融合层使用。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 18 层。
- **YAML 补充说明。** FSV7 with P5 block routing and independent P3 attention queries. / AIFI_P5RoutedP3 args: [P5 FFN width, P5 heads, P3 attention width, P3 heads]. / The two outputs are encoded P5 and refined P3. The latter feeds the original CCFF.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[[4, 9], 1, "AIFI_P5RoutedP3", [1024, 8, 96, 4]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P5RoutedP3.yaml#L22) |
| — | L11 `[10, 1, "GetIndexOutput", [1]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P5RoutedP3.yaml#L23) |
| — | L12 `[10, 1, "GetIndexOutput", [0]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P5RoutedP3.yaml#L24) |
| L17 `[[2, 4, 16], 1, "CCFFP2V7", [256, 128]]` | L19 `[[2, 11, 18], 1, "CCFFP2V7", [256, 128]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P5RoutedP3.yaml#L33) |
| L19 `[[-1, 16], 1, "Concat", [1]]` | L21 `[[-1, 18], 1, "Concat", [1]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P5RoutedP3.yaml#L35) |
| L22 `[[-1, 11], 1, "Concat", [1]]` | L24 `[[-1, 13], 1, "Concat", [1]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P5RoutedP3.yaml#L38) |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L26 `[[19, 22, 25], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P5RoutedP3.yaml#L41) |

**实现入口与构造签名**

- [AIFI_P5RoutedP3](../ultralytics/nn/extra_modules/aifi_p5_routed_p3.py#L18) · `AIFI_P5RoutedP3(channels, cm=1024, num_heads=8, fine_dim=96, fine_heads=4)` · `forward` 由本类实现。
- [GetIndexOutput](../ultralytics/nn/extra_modules/CTrans.py#L379) · `GetIndexOutput(index)` · `forward` 由本类实现。

#### YAML-060

**AIFI-P5RoutedP3V2** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P5RoutedP3V2.yaml)

- **设计与用途。** 将 P5 FFN 从 V1 的 1,024 增至 2,048，P3 写回换成前景条件门，并引入有界的 P3→P5 显著性回传。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 18 层。
- **YAML 补充说明。** FSV7 with P5 block routing, full BlockSparse P5 FFN width (cm=2048), / foreground-conditioned P3 writeback gate, and bounded P3->P5 detail feedback. / AIFI_P5RoutedP3V2 args: [P5 FFN width, P5 heads, P3 attention width, P3 heads]. / The two outputs are encoded P5 and refined P3. The latter feeds CCFFP2V7.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[[4, 9], 1, "AIFI_P5RoutedP3V2", [2048, 8, 96, 4]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P5RoutedP3V2.yaml#L23) |
| — | L11 `[10, 1, "GetIndexOutput", [1]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P5RoutedP3V2.yaml#L24) |
| — | L12 `[10, 1, "GetIndexOutput", [0]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P5RoutedP3V2.yaml#L25) |
| L17 `[[2, 4, 16], 1, "CCFFP2V7", [256, 128]]` | L19 `[[2, 11, 18], 1, "CCFFP2V7", [256, 128]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P5RoutedP3V2.yaml#L34) |
| L19 `[[-1, 16], 1, "Concat", [1]]` | L21 `[[-1, 18], 1, "Concat", [1]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P5RoutedP3V2.yaml#L36) |
| L22 `[[-1, 11], 1, "Concat", [1]]` | L24 `[[-1, 13], 1, "Concat", [1]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P5RoutedP3V2.yaml#L39) |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L26 `[[19, 22, 25], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-P5RoutedP3V2.yaml#L42) |

**实现入口与构造签名**

- [AIFI_P5RoutedP3V2](../ultralytics/nn/extra_modules/aifi_p5_routed_p3_v2.py#L17) · `AIFI_P5RoutedP3V2(channels, cm=2048, num_heads=8, fine_dim=96, fine_heads=4)` · `forward` 由本类实现。
- [GetIndexOutput](../ultralytics/nn/extra_modules/CTrans.py#L379) · `GetIndexOutput(index)` · `forward` 由本类实现。

#### YAML-061

**AIFI-PDSF-BlockSparse** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-PDSF-BlockSparse.yaml)

- **设计与用途。** PDSF 的两个极性分支都改用原版 BlockSparse 路由（块 4、top-4+自身）：路由器用块均值点积加固定正弦位置编码，PDSF 的学习型 K 编码与 Q/K/V 投影保持不变。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** PDSF with original BlockSparse routing: [block_size, topk]. Use imgsz=640. / RSRT-DETR PDSF replaces AIFI at layer 10. Use imgsz=640 (P5: 20x20).

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "PDSF_BlockSparse", [4, 4]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-PDSF-BlockSparse.yaml#L47) |

**实现入口与构造签名**

- [PDSF_BlockSparse](../ultralytics/nn/extra_modules/pdsf_block_sparse.py#L102) · `PDSF_BlockSparse(c1, block_size=4, topk=4, dropout=0.0)`

#### YAML-062

**AIFI-PDSF** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-PDSF.yaml)

- **设计与用途。** 第 10 层整体换成 RSRT-DETR 的 PDSF（DOI 10.1109/TGRS.2026.3677535）：全局极性注意力（qg 联合投影、5×5 DWConv、逐头幂参数）加 PDSF 自带 FFN，固定 20×20 输入。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** RSRT-DETR PDSF replaces AIFI at layer 10. Use imgsz=640 (P5: 20x20).

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "PDSF_Attention", []]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-PDSF.yaml#L46) |

**实现入口与构造签名**

- [PDSF_Attention](../ultralytics/nn/extra_modules/pdsf_attention.py#L235) · `PDSF_Attention(c1, dropout=0.0)` · `forward` 由本类实现。

#### YAML-063

**AIFI-PRepBN** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-PRepBN.yaml)

- **设计与用途。** 将 AIFI 两处 LN 换为 LN(x) + gamma*(BN(x)-LN(x))，gamma 从零起步，BN 在 B×N token 上统计。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** 方案三 PRepBN-AIFI: 渐进重参数化BN(SLAB ICML 2024); LN+gamma(BN-LN)零门控+2.6K, step-0等价
- **源码中的文献线索。** 灵感来源: SLAB: Efficient Transformers with Simplified Linear Attention and / - 论文机制(PRepBN): 以 BatchNorm 渐进替换 LayerNorm —— BN 训练更 / 可训练性缺口。论文在检测任务上验证过该组件。

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_PRepBN", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-PRepBN.yaml#L46) |

**实现入口与构造签名**

- [AIFI_PRepBN](../ultralytics/nn/extra_modules/aifi_prep_bn.py#L42) · `AIFI_PRepBN(c1, cm=1024, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-064

**AIFI-QHGate** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-QHGate.yaml)

- **设计与用途。** Query 条件逐头门控（Gated Attention, NeurIPS 2025 启发）：每头输出按当前 query 内容门控后再融合，让"哪个头对哪个 token 说话"内容自适应；原生 AIFI 框架（非 BlockSparse）上的对照版。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_QHGate", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-QHGate.yaml#L45) |

**实现入口与构造签名**

- [AIFI_QHGate](../ultralytics/nn/extra_modules/aifi_qhgate.py#L13) · `AIFI_QHGate(c1, cm=1024, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-065

**AIFI-QKNorm** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-QKNorm.yaml)

- **设计与用途。** 对稠密注意力投影后的 Q/K 按头做 L2 归一化，再用学习缩放控制 logits；不更改可见 token 集合。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **源码中的文献线索。** Dehghani et al., Google, arXiv:2302.05442 (2023).

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_QKNorm", [1024, 8, 1.0]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-QKNorm.yaml#L45) |

**实现入口与构造签名**

- [AIFI_QKNorm](../ultralytics/nn/extra_modules/aifi_qknorm.py#L106) · `AIFI_QKNorm(c1, cm=2048, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False, scale_init=1.0)` · `forward` 由本类实现。

#### YAML-066

**AIFI-RABSA** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-RABSA.yaml)

- **设计与用途。** 保留图像间稀疏掩码，先让 16 个内容自适应寄存器读取图像，再把其 K/V 接入主 softmax；另有零门控制的读出残差。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** AIFI_RABSA args: [cm, heads, block_size, topk, num_registers, use_content_prior, use_readout, gate_init]
- **源码中的文献线索。** ICLR 2024). Registers are written once per forward (dense read of all

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_RABSA", [1024, 8, 4, 4, 16, true, true, 0.0]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-RABSA.yaml#L47) |

**实现入口与构造签名**

- [AIFI_RABSA](../ultralytics/nn/extra_modules/aifi_rabsa.py#L175) · `AIFI_RABSA(c1, cm=2048, num_heads=8, block_size=4, topk=4, num_registers=16, use_content_prior=True, use_readout=True, gate_init=0.0, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-067

**AIFI-SAGFFN** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-SAGFFN.yaml)

- **设计与用途。** 原 BlockSparse 注意力保持，FFN 隐层每 token 乘 1+tanh(...)，以显著性门调整更新幅度。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** - FFN 隐层逐 token 增益 g = 1 + tanh(w_s^T h) ∈ (0,2), 背景token语义更新被 / 压缩、疑似目标token被放大; 无路由/无丢token/零分支, 全稠密并行 / - 无全局池化(区别于SE), 无隐层分裂门控(区别于SwiGLU/StarFFN) / - 参数增量 ~1.0K; w_s 零初始化 => step-0 前向与 AIFI_BlockSparse 逐位相等
- **仓库注释中的文献线索。** 方案二 SAG-FFN: 显著性自适应门控FFN (纯主位置5, 灵感: Mixture-of-Depths ICLR 2025)

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_SAGFFN", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-SAGFFN.yaml#L27) |

**实现入口与构造签名**

- [AIFI_SAGFFN](../ultralytics/nn/extra_modules/aifi_sag_ffn.py#L62) · `AIFI_SAGFFN(c1, cm=1024, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-068

**AIFI-SET** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-SET.yaml)

- **设计与用途。** 以 rFFT、复数卷积与学习增益提取频谱修正来构造 Q/K；V 仍来自原特征。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** AIFI replaced with AIFI_SET (Spectral-Enhanced AIFI for tiny object detection) / AIFI_SET: Dynamic Spectral Filter + Frequency-Gated Spatial Attention / - 2D rFFT → ComplexConv2d + learnable band prior → Sigmoid mask / - Hadamard product in frequency domain → 2D irFFT
- **源码中的文献线索。** Based on "SET: Spectral Enhancement for Tiny Object Detection" (CVF Open Access).

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_SET", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-SET.yaml#L35) |

**实现入口与构造签名**

- [AIFI_SET](../ultralytics/nn/extra_modules/aifi_spectral.py#L139) · `AIFI_SET(c1, cm=2048, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `_reset_parameters`, `forward` 由本类实现。

#### YAML-069

**AIFI-SigAttn** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-SigAttn.yaml)

- **设计与用途。** 每头用可调温度 tau 缩放 logits，权重使用逐键 sigmoid，不做行归一化；所有键可见，当前实现的 V 也接收位置编码。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **仓库注释中的文献线索。** 方案二 Sigmoid-AIFI: sigmoid注意力替换softmax(ICLR 2025 Apple最佳实践); +8(逐头温度), 替换式

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_SigAttn", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-SigAttn.yaml#L46) |

**实现入口与构造签名**

- [AIFI_SigAttn](../ultralytics/nn/extra_modules/aifi_sig_attn.py#L59) · `AIFI_SigAttn(c1, cm=1024, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-070

**AIFI-SLGM** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-SLGM.yaml)

- **设计与用途。** 查询加权对角几何：直接修正投影 Q/K logits（无 B·H·N·N·D 中间张量）；args [FFN, 头, eta_max, warmup_epochs, shrinkage, eps]，按真实零基 epoch 调度、30 epoch 饱和。不含 BlockSparse 的独立实验路线。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** Independent AIFI experiment: original FSV7 + global SLGM, NO BlockSparse. / AIFI_SLGM args: [FFN, heads, eta_max, warmup_epochs, shrinkage, eps]. / Schedule uses the actual zero-based training epoch, saturating at epoch 30.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_SLGM", [1024, 8, 0.25, 30, 0.1, 1e-06]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-SLGM.yaml#L19) |

**实现入口与构造签名**

- [AIFI_SLGM](../ultralytics/nn/extra_modules/aifi_slgm.py#L61) · `AIFI_SLGM(c1, cm=2048, num_heads=8, eta_max=0.25, warmup_epochs=30, shrinkage=0.1, eps=1e-06, dropout=0.0, act=None, normalize_before=False)`

#### YAML-071

**AIFI-SpatialPrior** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-SpatialPrior.yaml)

- **设计与用途。** 四个空间头用内容自适应的椭圆衰减，另四个头保留原语义打分。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **论文依据。** [LocAtViT（ICLR 2026）](https://proceedings.iclr.cc/paper_files/paper/2026/hash/e71e440a5d5af1529c948dbf1c2ec52a-Abstract-Conference.html) · [Learning Spatial Decay（AAAI 2026）](https://doi.org/10.1609/aaai.v40i10.37739)

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_SpatialPrior", [1024, 8, 4]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-SpatialPrior.yaml#L45) |

**实现入口与构造签名**

- [AIFI_SpatialPrior](../ultralytics/nn/extra_modules/aifi_spatial_prior.py#L14) · `AIFI_SpatialPrior(c1, cm=1024, num_heads=8, spatial_heads=4, adaptive=True)` · `forward` 由本类实现。

#### YAML-072

**AIFI-TGHBSA** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-TGHBSA.yaml)

- **设计与用途。** 在原版块稀疏路径旁增设二维块超图，用带距离衰减的动态关联汇聚并回写，学习门融合两路。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** + AIFI_TGHBSA (TG-HBSA: Topology-Guided Hypergraph Block-Sparse AIFI) / AIFI_TGHBSA = BlockSparseAttention (V1, branch A) / + gated residual fusion / Branch A: intra-block token interaction + top-k block routing (locality)
- **仓库注释中的文献线索。** + HypergraphBlockBridge (NeurIPS 2024 Hyper-YOLO inspired, branch B)

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_TGHBSA", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-TGHBSA.yaml#L34) |

**实现入口与构造签名**

- [AIFI_TGHBSA](../ultralytics/nn/extra_modules/aifi_tg_hbsa.py#L106) · `AIFI_TGHBSA(c1, cm=2048, num_heads=8, block_size=4, topk=4, num_hyperedges=8, d=128, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-073

**AIFI-TokenSwap** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-TokenSwap.yaml)

- **设计与用途。** 从 S 出发，保留自身块和键数量。当前配置最多对 10% 的 P5 查询块，用 4 个块外 token 替换一个已选的非自身块；是否交换由跨头、块内平均的稠密注意力权重决定。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **仓库注释中的文献线索。** FSV7 BlockSparse V1 + equal-budget token swap (VecAttention, CVPR 2026).

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparseTokenSwap", [1024, 8, 4, 4, {"max_fraction": 0.1, "min_gain": 0.02, "min_ratio": 1.25, "start_epoch": 0, "full_epoch": 1}]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-TokenSwap.yaml#L19) |

**实现入口与构造签名**

- [AIFI_BlockSparseTokenSwap](../ultralytics/nn/extra_modules/aifi_token_swap.py#L83) · `AIFI_BlockSparseTokenSwap(c1, cm=1024, num_heads=8, block_size=4, topk=4, swap_params=None, **kwargs)`

#### YAML-074

**AIFI-TWCBS** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-TWCBS.yaml)

- **设计与用途。** 按可能匹配的 TWCBS 配置：原版 BlockSparse 做第一次更新，再对更新后的特征跑共享权重的第二程，由零门控制校正量。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** TWC-BS 方案二: 二程校正式输出融合(主4+配套6, Twicing ICLR2025); 共享权重第二程, 零门控, +256, step-0等价冠军
- **仓库注释中的文献线索。** TWC-BS 方案二: 二程校正式输出融合(主4+配套6, Twicing ICLR2025); 共享权重第二程, 零门控, +256, step-0等价冠军

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_TWCBS", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-TWCBS.yaml#L46) |

**实现入口与构造签名**

- [AIFI_TWCBS](../ultralytics/nn/extra_modules/aifi_twc_bs.py#L25) · `AIFI_TWCBS(c1, cm=1024, num_heads=8, block_size=4, topk=4, shared=True, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-075

**AIFI-UPLiFT** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-UPLiFT.yaml)

- **设计与用途。** UPLiFT 式高分辨率细节分支（位置 4）：双输入 [guide=P3, value=P5_proj]，P3 guide 经 LocalAttender 上采样对齐 P5 后以零初始化门控残差回注，把高层语义交互与高分辨率细节解耦。未训练。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** AIFI_UPLiFT uses P3 as the high-resolution guide and P5 as the value stream.
- **源码中的文献线索。** CVPR 2026.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[[4, 9], 1, "AIFI_UPLiFT", [256, 1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI-UPLiFT.yaml#L21) |

**实现入口与构造签名**

- [AIFI_UPLiFT](../ultralytics/nn/extra_modules/aifi_uplift.py#L102) · `AIFI_UPLiFT(in_channels, embed_dim=256, cm=1024, num_heads=8, num_connected=5, dropout=0.0, act=nn.GELU(), normalize_before=False, conv_res=True, temperature=10000.0)` · `forward` 由本类实现。

#### YAML-076

**AIFI_CondPEBlockSparse** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_CondPEBlockSparse.yaml)

- **设计与用途。** V1 + 内容条件化位置编码：静态 2D sincos 保留为位置锚，轻量 conv 生成器（dw3x3→GELU→1x1）产出内容相关位置调制 pos(x)=sincos+gate·conv(x)，让拥挤小目标区获得比空旷背景更细的空间标注。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **源码中的文献线索。** 1. Block-sparse token routing (BlockSparse, sparse-vggt CVPR 2026):

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_CondPEBlockSparse", [1024, 8, 4, 4]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_CondPEBlockSparse.yaml#L45) |

**实现入口与构造签名**

- [AIFI_CondPEBlockSparse](../ultralytics/nn/extra_modules/aifi_condpe_block_sparse.py#L130) · `AIFI_CondPEBlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-077

**AIFI_ContextCluster** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_ContextCluster.yaml)

- **设计与用途。** 用 64 个可学习中心对 P5 token 反复软分配、更新中心，在中心间交换信息后广播回原网格。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **源码中的文献线索。** Mechanism (Context Clusters, ICCV 2023 oral; Slot Attention, NeurIPS 2020):

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_ContextCluster", [1024, 64]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_ContextCluster.yaml#L45) |

**实现入口与构造签名**

- [AIFI_ContextCluster](../ultralytics/nn/extra_modules/aifi_context_cluster.py#L80) · `AIFI_ContextCluster(c1, cm=2048, num_clusters=64, num_heads=4, num_iters=2, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-078

**AIFI_ForegroundGuided** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_ForegroundGuided.yaml)

- **设计与用途。** 用 GT 框投影到 P5 的前景标签训练 token 分类器，推理用其预测给稠密注意力 logits 加可门控的先验。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **源码中的文献线索。** Mechanism (Focus-DETR, ICLR 2023 / Sparse DETR, ICLR 2022):

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_ForegroundGuided", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_ForegroundGuided.yaml#L45) |

**实现入口与构造签名**

- [AIFI_ForegroundGuided](../ultralytics/nn/extra_modules/aifi_foreground_guided.py#L137) · `AIFI_ForegroundGuided(c1, cm=2048, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False, fg_hidden=64, fg_pos_weight=5.0)` · `forward` 由本类实现。

#### YAML-079

**AIFI_FoundationDistill** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_FoundationDistill.yaml)

- **设计与用途。** 以稠密 AIFI 为前向，训练时从离线 .npy 教师特征为 P5 token 加余弦对齐；需要可用的教师目录、样本名和匹配的空间坐标。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **源码中的文献线索。** anchors: SAM ICCV 2023 / DINOv2 2023 + distillation-into-detector works

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_FoundationDistill", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_FoundationDistill.yaml#L45) |

**实现入口与构造签名**

- [AIFI_FoundationDistill](../ultralytics/nn/extra_modules/aifi_foundation_distill.py#L166) · `AIFI_FoundationDistill(c1, cm=2048, num_heads=8, ref_root=None, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-080

**AIFI_RegisterBlockSparse** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_RegisterBlockSparse.yaml)

- **设计与用途。** 把可学习寄存器与图像 token 拼进同一次块稀疏注意力；图像行总能读寄存器列，寄存器输出训练时还接受图级类别 BCE。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **源码中的文献线索。** 1. Block-sparse token routing (BlockSparse, sparse-vggt CVPR 2026): / Registers, ICLR 2024): M position-free learnable tokens absorb global

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_RegisterBlockSparse", [1024, 8, 4, 4, 16, 10]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_RegisterBlockSparse.yaml#L45) |

**实现入口与构造签名**

- [AIFI_RegisterBlockSparse](../ultralytics/nn/extra_modules/aifi_register_block_sparse.py#L168) · `AIFI_RegisterBlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, num_registers=16, nc=10, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-081

**AIFI_RegisterMemory** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_RegisterMemory.yaml)

- **设计与用途。** Amodal register 记忆（ICLR 2024 registers 思想）：16 个可学习 register token 与图像 token 共同参与注意力，为"看不见的部分"（遮挡/模态）提供全局写位；训练期加 GT 类别接地 BCE（只监督 register 池化）。位置 2 的最低门槛探针。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **源码中的文献线索。** Mechanism (Registers: "Vision Transformers Need Registers", ICLR 2024):

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_RegisterMemory", [1024, 8, 16, 10]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_RegisterMemory.yaml#L45) |

**实现入口与构造签名**

- [AIFI_RegisterMemory](../ultralytics/nn/extra_modules/aifi_register_memory.py#L112) · `AIFI_RegisterMemory(c1, cm=2048, num_heads=8, num_registers=16, nc=10, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-082

**AIFI_RetrievalAugmented** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_RetrievalAugmented.yaml)

- **设计与用途。** 基础版稠密图内注意力之外，从跨图 FIFO 队列中按 token 相似度检索，并经零门注入；训练更新队列，验证复用。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **源码中的文献线索。** Mechanism (RAT: Retrieval-Augmented Transformer, NeurIPS 2024): / Reference: RAT (NeurIPS 2024).

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_RetrievalAugmented", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_RetrievalAugmented.yaml#L45) |

**实现入口与构造签名**

- [AIFI_RetrievalAugmented](../ultralytics/nn/extra_modules/aifi_retrieval_augmented.py#L129) · `AIFI_RetrievalAugmented(c1, cm=2048, num_heads=8, mem_size=8192, num_sampled=64, retrieve_k=64, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-083

**AIFI_RetrievalBlockSparse** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_RetrievalBlockSparse.yaml)

- **设计与用途。** 把图内路径换为原版块稀疏，另接位置无关的跨图 token 检索分支，由独立零门加入。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **源码中的文献线索。** 1. Block-sparse token routing (BlockSparse, sparse-vggt CVPR 2026): / 2. Cross-image retrieval memory (RA-AIFI; RAT, NeurIPS 2024): a

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_RetrievalBlockSparse", [1024, 8, 4, 4]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_RetrievalBlockSparse.yaml#L45) |

**实现入口与构造签名**

- [AIFI_RetrievalBlockSparse](../ultralytics/nn/extra_modules/aifi_retrieval_block_sparse.py#L182) · `AIFI_RetrievalBlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, mem_size=8192, num_sampled=64, retrieve_k=64, min_fill=256, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-084

**AIFI_SelectiveScan** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_SelectiveScan.yaml)

- **设计与用途。** VMamba 式 4 方向选择性扫描（SS2D）mixer 替代 MHSA：输入依赖的 Δ/B/C 参数 + 4 个扫描方向聚合全局上下文，纯 PyTorch 实现（无 CUDA 核），线性复杂度替代二次注意力。未训练。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **源码中的文献线索。** Mechanism (VMamba: Visual State Space Model, NeurIPS 2024; LocalMamba, / ECCV 2024): a 2D Selective Scan (SS2D) replaces softmax attention - tokens

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_SelectiveScan", [1024]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIFI_SelectiveScan.yaml#L45) |

**实现入口与构造签名**

- [AIFI_SelectiveScan](../ultralytics/nn/extra_modules/aifi_selective_scan.py#L107) · `AIFI_SelectiveScan(c1, cm=2048, d_state=16, dt_rank=16, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-126

**HSB-P4Anchor** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-HSB-P4Anchor.yaml)

- **设计与用途。** P5 保留 BlockSparse，P4 增加带零初始化残差缩放的块稀疏交互，并通过独立门读取 5×5 池化得到的 25 个 P5 摘要锚。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 17 层。
- **YAML 补充说明。** 方案三 HS-A (Anchor): S5 保留 AIFI_BlockSparse + P4 块稀疏交互 + 25 个 P5 块 / 摘要锚只读分支(Y5_up 固定 5x5 池化, 零新增投影参数; 1600x25 小 MHA 独立分支, / 零初始化标量门 g_a => step-0 等价于方案一)。 / - 与失败 RABSA 寄存器的边界: 锚点是真实 P5 特征(跨尺度/单向/不写回),
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-HSB-P4Anchor.yaml#L28) |
| — | L14 `[[12, 13], 1, "AIFI_HSB", [1024, 8, 5]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-HSB-P4Anchor.yaml#L34) |
| L14 `[[-2, -1], 1, "Concat", [1]]` | L15 `[[12, 14], 1, "Concat", [1]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-HSB-P4Anchor.yaml#L35) |
| L17 `[[2, 4, 16], 1, "CCFFP2V7", [256, 128]]` | L18 `[[2, 4, 17], 1, "CCFFP2V7", [256, 128]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-HSB-P4Anchor.yaml#L40) |
| L19 `[[-1, 16], 1, "Concat", [1]]` | L20 `[[-1, 17], 1, "Concat", [1]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-HSB-P4Anchor.yaml#L44) |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L25 `[[18, 21, 24], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-HSB-P4Anchor.yaml#L52) |

**实现入口与构造签名**

- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。
- [AIFI_HSB](../ultralytics/nn/extra_modules/aifi_hetero_scale.py#L75) · `AIFI_HSB(c1, cm=1024, num_heads=8, anchor_grid=0, block_size=4, topk=4, dropout=0.0, act=nn.GELU())` · `forward` 由本类实现。

#### YAML-127

**HSB-P4BlockSparse** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-HSB-P4BlockSparse.yaml)

- **设计与用途。** P5 保留 BlockSparse，额外在投影后的 P4 上做条带块稀疏注意力和 FFN；anchor_grid=0，没有 P5 锚读取。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 17 层。
- **YAML 补充说明。** 方案一 HS-BS (Hetero-Scale Block-Sparse): S5 保留 AIFI_BlockSparse 冠军主干, / P4 input_proj 之后、FPN concat 之前插入一层同构块稀疏尺度内交互。 / - P4 = 40x40 = 1600 token, 400 个 1x4 条带块, top-4 路由(信息密度 ~1%) / - pre-norm + 零初始化逐通道门 g1/g2 => step-0 与冠军拓扑逐位相等
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-HSB-P4BlockSparse.yaml#L28) |
| — | L14 `[[12, 13], 1, "AIFI_HSB", [1024, 8, 0]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-HSB-P4BlockSparse.yaml#L34) |
| L14 `[[-2, -1], 1, "Concat", [1]]` | L15 `[[12, 14], 1, "Concat", [1]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-HSB-P4BlockSparse.yaml#L35) |
| L17 `[[2, 4, 16], 1, "CCFFP2V7", [256, 128]]` | L18 `[[2, 4, 17], 1, "CCFFP2V7", [256, 128]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-HSB-P4BlockSparse.yaml#L40) |
| L19 `[[-1, 16], 1, "Concat", [1]]` | L20 `[[-1, 17], 1, "Concat", [1]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-HSB-P4BlockSparse.yaml#L44) |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L25 `[[18, 21, 24], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-HSB-P4BlockSparse.yaml#L52) |

**实现入口与构造签名**

- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。
- [AIFI_HSB](../ultralytics/nn/extra_modules/aifi_hetero_scale.py#L75) · `AIFI_HSB(c1, cm=1024, num_heads=8, anchor_grid=0, block_size=4, topk=4, dropout=0.0, act=nn.GELU())` · `forward` 由本类实现。

#### YAML-128

**HSB-P4Relocated** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-HSB-P4Relocated.yaml)

- **设计与用途。** 交互位置搬家：S5 的 AIFI 交互整体移除（恒等直通），交互预算全部转移到 P4（独立权重、同模块）；参数净变化 ~0（−0.79M/+0.79M），+2.9 GFLOPs。与方案一构成"交互位置 × 交互存在性"2x2 归因实验：若本方案 ≥ 方案一，则交互收益属于 P4 而非 S5。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 17 层。
- **YAML 补充说明。** 方案二 HS-R (Relocation): 尺度内交互整体搬家——S5 的 AIFI 换成恒等直通, / 交互预算全部转移到 P4(独立权重, 与方案一同模块)。 / - 参数量净变化 ~0 (移除 S5 层 -0.79M, 新增 P4 层 +0.79M) / - GFLOPs 净 +2.9G(+3.8%); 显存注意同方案一(P4 注意力矩阵 ~330MB)

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_Passthrough", []]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-HSB-P4Relocated.yaml#L27) |
| — | L14 `[[12, 13], 1, "AIFI_HSB", [1024, 8, 0]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-HSB-P4Relocated.yaml#L33) |
| L14 `[[-2, -1], 1, "Concat", [1]]` | L15 `[[12, 14], 1, "Concat", [1]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-HSB-P4Relocated.yaml#L34) |
| L17 `[[2, 4, 16], 1, "CCFFP2V7", [256, 128]]` | L18 `[[2, 4, 17], 1, "CCFFP2V7", [256, 128]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-HSB-P4Relocated.yaml#L39) |
| L19 `[[-1, 16], 1, "Concat", [1]]` | L20 `[[-1, 17], 1, "Concat", [1]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-HSB-P4Relocated.yaml#L43) |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L25 `[[18, 21, 24], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-HSB-P4Relocated.yaml#L51) |

**实现入口与构造签名**

- [AIFI_Passthrough](../ultralytics/nn/extra_modules/aifi_hetero_scale.py#L34) · `AIFI_Passthrough(c1)` · `forward` 由本类实现。
- [AIFI_HSB](../ultralytics/nn/extra_modules/aifi_hetero_scale.py#L75) · `AIFI_HSB(c1, cm=1024, num_heads=8, anchor_grid=0, block_size=4, topk=4, dropout=0.0, act=nn.GELU())` · `forward` 由本类实现。

### 配置分组-3

**解码器与 Query（9）**

| 配置 | 文件 | 详情 |
| --- | --- | --- |
| Decoder-CIR | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-CIR.yaml) | [查看](#yaml-092) |
| Decoder-FSGSA | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-FSGSA.yaml) | [查看](#yaml-093) |
| Decoder-P2Proposal32 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-P2Proposal32.yaml) | [查看](#yaml-094) |
| Decoder-P3EdgeRead-L23 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-P3EdgeRead-L23.yaml) | [查看](#yaml-095) |
| Decoder-P3EdgeRead | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-P3EdgeRead.yaml) | [查看](#yaml-096) |
| Decoder-P3EdgeRefine | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-P3EdgeRefine.yaml) | [查看](#yaml-097) |
| Decoder-PCSSA | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-PCSSA.yaml) | [查看](#yaml-098) |
| Decoder-RGCSA | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-RGCSA.yaml) | [查看](#yaml-099) |
| Decoder-RGCSAv2 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-RGCSAv2.yaml) | [查看](#yaml-100) |

#### YAML-092

**Decoder-CIR** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-CIR.yaml)

- **设计与用途。** 内容感知双线性插值（ContentAwareBilinear）：只改末层 P3（level 0）匹配 query 的采样插值——同样四个格点邻居（含虚零填充），权重由内容预测而非固定双线性系数；args：[nc, hd, nq, ndp, nh, ndl, kappa_max=0.5, warmup=30, level=0]。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** Independent Decoder experiment: original FSV7, standard AIFI, original loss. / CIR args: [nc,hidden,queries,points,heads,layers,kappa_max,warmup_epochs,level]. / Only final-layer P3 (level 0) matching-query interpolation changes.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderCIR", ["nc", 256, 300, 4, 8, 3, 0.5, 30, 0]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-CIR.yaml#L33) |

**实现入口与构造签名**

- [RTDETRDecoderCIR](../ultralytics/nn/extra_modules/decoder_cir.py#L123) · `RTDETRDecoderCIR(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, kappa_max=0.5, warmup_epochs=30, level=0, **kwargs)`

#### YAML-093

**Decoder-FSGSA** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-FSGSA.yaml)

- **设计与用途。** 自注意力输出门控调制（LSNet, CVPR 2025"看大聚焦小"门控迁移）：注意力输出不作为内容加性注入（标准残差会把其他 query 的平均内容灌入，密集场景导致 query 同质化/过度去重/漏检），而是作为门控信号调制 query 自身：q' = q + q⊙tanh(MLP(A))·gamma；gamma 零初始化、MLP 常规初始化（单守门防双零死锁）；+33K 参数。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** 方案一 FSG-SA: 自注意力输出门控调制(LSNet CVPR2025); +33K, step-0等价
- **仓库注释中的文献线索。** 方案一 FSG-SA: 自注意力输出门控调制(LSNet CVPR2025); +33K, step-0等价

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderFSGSA", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-FSGSA.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoderFSGSA](../ultralytics/nn/extra_modules/decoder_fsg_sa.py#L43) · 构造参数由父类继承。

#### YAML-094

**Decoder-P2Proposal32** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-P2Proposal32.yaml)

- **设计与用途。** 独立 stride-4 P2 提议：解码器输入在 F3–F5 之外增加第 4 路输入（P2，层 2），单独排序产出 32 个 P2 提议槽与原 300 查询共同解码（args 尾部 32, 96）；解码层索引保持原样。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** Standard FSV7 AIFI with independent P2 proposals at the decoder input.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23, 2], 1, "RTDETRDecoderP2Proposal", ["nc", 256, 300, 4, 8, 3, 32, 96]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-P2Proposal32.yaml#L37) |

**实现入口与构造签名**

- [RTDETRDecoderP2Proposal](../ultralytics/nn/extra_modules/decoder_p2_proposal.py#L17) · `RTDETRDecoderP2Proposal(nc, ch, hd, nq, ndp, nh, ndl, p2_queries=32, p2_dim=96)` · `forward` 由本类实现。

#### YAML-095

**Decoder-P3EdgeRead-L23** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-P3EdgeRead-L23.yaml)

- **设计与用途。** 唯一差异：开启层 2 上下文读取 + 层 3 边界读取（倒数第二层先读 P3 上下文、末层再读边界），两层渐进版。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** FSV7 with layer-2 P3 context and layer-3 P3 boundary readout. / Backbone, standard AIFI and fusion are the original FSV7.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderP3EdgeRead", ["nc", 256, 300, 4, 8, 3, {"use_context": true, "proj_dim": 32, "stride": 8, "min_side_px": 4.0, "max_size_px": 48.0, "max_radius_px": 4.0, "max_offset_px": 2.0, "max_strength": 0.25, "max_context_strength": 0.15}]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-P3EdgeRead-L23.yaml#L35) |

**实现入口与构造签名**

- [RTDETRDecoderP3EdgeRead](../ultralytics/nn/extra_modules/decoder_p3_edge_read.py#L197) · `RTDETRDecoderP3EdgeRead(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=3, read_params=None, **kwargs)`

#### YAML-096

**Decoder-P3EdgeRead** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-P3EdgeRead.yaml)

- **设计与用途。** P3 边界读取（末层框回归前）：共享 P3 投影 + 四边读取（四条边各自的 P3 特征描述子）注入最后一层的 bbox 回归输入——治"框回归只看 query 内容、不看高分辨率边缘证据"。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** FSV7 with P3 boundary readout before layer-3 box regression. / Backbone, standard AIFI and fusion are the original FSV7.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderP3EdgeRead", ["nc", 256, 300, 4, 8, 3, {"use_context": false, "proj_dim": 32, "stride": 8, "min_side_px": 4.0, "max_size_px": 48.0, "max_radius_px": 4.0, "max_offset_px": 2.0, "max_strength": 0.25}]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-P3EdgeRead.yaml#L35) |

**实现入口与构造签名**

- [RTDETRDecoderP3EdgeRead](../ultralytics/nn/extra_modules/decoder_p3_edge_read.py#L197) · `RTDETRDecoderP3EdgeRead(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=3, read_params=None, **kwargs)`

#### YAML-097

**Decoder-P3EdgeRefine** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-P3EdgeRefine.yaml)

- **设计与用途。** 有界四边精修（ArgMatch, ICCV 2025 局部相关性启发）：对每条预测边读取 P3 内/外侧特征相关性，输出有界的边精修量——与 P3EdgeRead 的区别是"读取后主动修正边"而非"读取后注入回归输入"。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **仓库注释中的文献线索。** Standard-AIFI FSV7 + final P3 edge readout (ArgMatch, ICCV 2025).

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderP3EdgeRefine", ["nc", 256, 300, 4, 8, 3, {"proj_dim": 16, "stride": 8, "min_side_px": 4.0, "max_size_px": 48.0, "max_shift_px": 4.0, "temperature": 0.25, "max_strength": 1.0, "start_epoch": 0, "full_epoch": 1}]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-P3EdgeRefine.yaml#L33) |

**实现入口与构造签名**

- [RTDETRDecoderP3EdgeRefine](../ultralytics/nn/extra_modules/decoder_p3_edge_refine.py#L138) · `RTDETRDecoderP3EdgeRefine(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, refine_params=None, **kwargs)`

#### YAML-098

**Decoder-PCSSA** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-PCSSA.yaml)

- **设计与用途。** **层递进竞争温度调度**（Edge-RecViT, CVPR 2026 表征塌缩治理）：每层一个可学习温度标量 lambda_l=1+delta_l（delta 零初始化），以缩放 query 输入的方式精确缩放自注意力 logits（W_q 线性 ⇒ logits×lambda，k/v 不动，softmax 语义与 -inf 掩码不受影响）。预期学习形态：浅层 lambda<1 软化探索、深层 lambda>1 锐化去重——把"先探索后去重"变成可微分课程；参数增量 = 3 个标量（可融合进 QK 权重导出，TRT 零新增算子）。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** 方案三 PCS-SA: 层递进竞争温度调度(Edge-RecViT CVPR2026); +3标量, step-0等价
- **仓库注释中的文献线索。** 方案三 PCS-SA: 层递进竞争温度调度(Edge-RecViT CVPR2026); +3标量, step-0等价

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderPCSSA", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-PCSSA.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoderPCSSA](../ultralytics/nn/extra_modules/decoder_pcs_sa.py#L43) · 构造参数由父类继承。

#### YAML-099

**Decoder-RGCSA** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-RGCSA.yaml)

- **设计与用途。** **参考几何对应 logit 偏置**（RefPose, CVPR 2025 原则级迁移）：基线自注意力打分完全不知道 query 几何状态——空间相距半张图的 query 与真正空间重叠的竞争者被打分一视同仁。每对 query 的参考框相对几何（尺度归一化中心距 + 对数尺寸比）经小 MLP 生成逐头加性 logit 偏置，以 float attn_mask 注入标准 MHA：`logits' = logits + gamma·MLP(rel(b_i,b_j))`；QKV/softmax/残差全原样；+0.8K，<0.02 GFLOPs。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** 方案二 RGC-SA: 参考几何对应logit偏置(RefPose CVPR2025); +0.8K, step-0等价
- **仓库注释中的文献线索。** 方案二 RGC-SA: 参考几何对应logit偏置(RefPose CVPR2025); +0.8K, step-0等价

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderRGCSA", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-RGCSA.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoderRGCSA](../ultralytics/nn/extra_modules/decoder_rgc_sa.py#L57) · 构造参数由父类继承。

#### YAML-100

**Decoder-RGCSAv2** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-RGCSAv2.yaml)

- **设计与用途。** RGCSA **V2 重构**（decoder_rgc_sa_v2.py，基于 v1 两条诊断）：诊断 1——v1 几何 logit 偏置无界（layer1 偏置 std≈141 ≫ 内容 logits O(1~5)），softmax 饱和后内容通路（QK）梯度被饿死、注意力退化为几何硬路由；诊断 2——logit 偏置只改混合权重、内容永远流不进 bbox/score head（val_giou 与 base 持平、AP75 零贡献）。V2 = **通路 A**（关系打分修复：rel 5 维 → 共享 RelEncoder → 每层 LayerScale 零初始化，动态范围有界）+ **通路 B**（几何消息传递：把相对几何作为消息显式写入内容通道，补 bbox/score head 的几何输入）。超参默认即 B-heavy：rel_hidden=64, gmp_hidden=256, gmp_layers=2, bias_max=4.0。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** 鏂规浜?RGC-SA: 鍙傝€冨嚑浣曞搴攍ogit鍋忕疆(RefPose CVPR2025); +0.8K, step-0绛変环 / RGCSA-V2 超参(可选, 默认即 B-heavy): rel_hidden=64, gmp_hidden=256, gmp_layers=2, bias_max=4.0
- **仓库注释中的文献线索。** 鏂规浜?RGC-SA: 鍙傝€冨嚑浣曞搴攍ogit鍋忕疆(RefPose CVPR2025); +0.8K, step-0绛変环

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderRGCSAV2", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-Decoder-RGCSAv2.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoderRGCSAV2](../ultralytics/nn/extra_modules/decoder_rgc_sa_v2.py#L101) · 构造参数由父类继承。

### 配置分组-4

**训练损失与匹配（68）**

| 配置 | 文件 | 详情 |
| --- | --- | --- |
| AIoUInnerIoU | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIoUInnerIoU.yaml) | [查看](#yaml-085) |
| ASIoUInnerIoU | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-ASIoUInnerIoU.yaml) | [查看](#yaml-086) |
| BQG-VFL | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-BQG-VFL.yaml) | [查看](#yaml-087) |
| CrossLayerBoxDistill | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-CrossLayerBoxDistill.yaml) | [查看](#yaml-090) |
| DAInterpIoU | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DAInterpIoU.yaml) | [查看](#yaml-091) |
| DSAW-b1 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-b1.yaml) | [查看](#yaml-102) |
| DSAW-CandidateFocus | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-CandidateFocus.yaml) | [查看](#yaml-103) |
| DSAW-cls | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-cls.yaml) | [查看](#yaml-104) |
| DSAW-geo | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-geo.yaml) | [查看](#yaml-105) |
| DSAW-static | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-static.yaml) | [查看](#yaml-106) |
| DSAW-v2 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v2.yaml) | [查看](#yaml-107) |
| DSAW-v4-Edge | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v4-Edge.yaml) | [查看](#yaml-108) |
| DSAW-v4-GIoU | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v4-GIoU.yaml) | [查看](#yaml-109) |
| DSAW-v4-IoUOnly-TCR-RankOnly | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v4-IoUOnly-TCR-RankOnly.yaml) | [查看](#yaml-110) |
| DSAW-v4-IoUOnly-TCR | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v4-IoUOnly-TCR.yaml) | [查看](#yaml-111) |
| DSAW-v4-IoUOnly | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v4-IoUOnly.yaml) | [查看](#yaml-112) |
| DSAW-v4 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v4.yaml) | [查看](#yaml-113) |
| DSAW-v5 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v5.yaml) | [查看](#yaml-114) |
| DSAW-v6 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v6.yaml) | [查看](#yaml-115) |
| DSAW-v7 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v7.yaml) | [查看](#yaml-116) |
| DSAW-v8-TCR-RankOnly | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v8-TCR-RankOnly.yaml) | [查看](#yaml-117) |
| DSAW-v8-TCR | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v8-TCR.yaml) | [查看](#yaml-118) |
| DSAW | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW.yaml) | [查看](#yaml-119) |
| FocalerInterpIoU | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-FocalerInterpIoU.yaml) | [查看](#yaml-120) |
| GBC | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-GBC.yaml) | [查看](#yaml-122) |
| GCD-IoUScale | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-GCD-IoUScale.yaml) | [查看](#yaml-123) |
| GCD-X2 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-GCD-X2.yaml) | [查看](#yaml-124) |
| GCD | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-GCD.yaml) | [查看](#yaml-125) |
| InnerInterpIoU | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-InnerInterpIoU.yaml) | [查看](#yaml-130) |
| InnerInterpIoUDSAW3 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-InnerInterpIoUDSAW3.yaml) | [查看](#yaml-131) |
| InnerIoU | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-InnerIoU.yaml) | [查看](#yaml-132) |
| InnerMPDIoU | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-InnerMPDIoU.yaml) | [查看](#yaml-133) |
| InnerPIoU | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-InnerPIoU.yaml) | [查看](#yaml-134) |
| InnerPIoU2 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-InnerPIoU2.yaml) | [查看](#yaml-135) |
| InnerSIoU | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-InnerSIoU.yaml) | [查看](#yaml-136) |
| InterpIoU | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-InterpIoU.yaml) | [查看](#yaml-137) |
| JitteringIoU-InnerIoU | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-JitteringIoU-InnerIoU.yaml) | [查看](#yaml-138) |
| JitteringIoU | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-JitteringIoU.yaml) | [查看](#yaml-139) |
| LateMarginalCoverage | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-LateMarginalCoverage.yaml) | [查看](#yaml-140) |
| MalInterpIoU | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-MalInterpIoU.yaml) | [查看](#yaml-142) |
| MalShape | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-MalShape.yaml) | [查看](#yaml-143) |
| MGIoU-HBB-InnerIoU | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-MGIoU-HBB-InnerIoU.yaml) | [查看](#yaml-144) |
| MGIoU-HBB-IoUScale | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-MGIoU-HBB-IoUScale.yaml) | [查看](#yaml-145) |
| MGIoU-HBB-X2 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-MGIoU-HBB-X2.yaml) | [查看](#yaml-146) |
| MGIoU-HBB-X4 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-MGIoU-HBB-X4.yaml) | [查看](#yaml-147) |
| MGIoU-HBB | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-MGIoU-HBB.yaml) | [查看](#yaml-148) |
| NeighborOverlap | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-NeighborOverlap.yaml) | [查看](#yaml-149) |
| PEQVFL | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-PEQVFL.yaml) | [查看](#yaml-152) |
| QuerySupplement | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-QuerySupplement.yaml) | [查看](#yaml-154) |
| QuerySupplementDecode | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-QuerySupplementDecode.yaml) | [查看](#yaml-155) |
| SDLoss | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SDLoss.yaml) | [查看](#yaml-156) |
| ShapeIoU | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-ShapeIoU.yaml) | [查看](#yaml-158) |
| SQA | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SQA.yaml) | [查看](#yaml-159) |
| SQAv2 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SQAv2.yaml) | [查看](#yaml-160) |
| SRMAL-g1p0 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SRMAL-g1p0.yaml) | [查看](#yaml-162) |
| SRMAL-g1p5 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SRMAL-g1p5.yaml) | [查看](#yaml-163) |
| SRMAL-g2p5 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SRMAL-g2p5.yaml) | [查看](#yaml-164) |
| SRMAL-noAlign | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SRMAL-noAlign.yaml) | [查看](#yaml-165) |
| SRMAL-pureMAL | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SRMAL-pureMAL.yaml) | [查看](#yaml-166) |
| SRMAL-t16 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SRMAL-t16.yaml) | [查看](#yaml-167) |
| SRMAL-t64 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SRMAL-t64.yaml) | [查看](#yaml-168) |
| SRMAL | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SRMAL.yaml) | [查看](#yaml-169) |
| SUAL-B | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SUAL-B.yaml) | [查看](#yaml-170) |
| SUAL | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SUAL.yaml) | [查看](#yaml-171) |
| ThermalInnerIoU | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-ThermalInnerIoU.yaml) | [查看](#yaml-172) |
| TSL | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-TSL.yaml) | [查看](#yaml-173) |
| VBGK | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-VBGK.yaml) | [查看](#yaml-174) |
| WHRatioAux | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-WHRatioAux.yaml) | [查看](#yaml-175) |

#### YAML-085

**AIoUInnerIoU** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AIoUInnerIoU.yaml)

- **设计与用途。** AIoU（自适应 IoU + 边缘对齐惩罚）+ Inner 辅助框 1.25（外扩口径）。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** Third innovation point: AIoU + Inner-IoU -> A-Inner-IoU / Inner-IoU: Scale both predicted and GT boxes by a ratio (center-fixed) / before computing IoU. ratio > 1 (UAV-DETR default: 1.25) gives softer / gradients for low-IoU predictions; ratio < 1 makes IoU more sensitive

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"aiou_inner"` | — |
| `loss_params.inner_ratio` | — | `1.25` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossAInnerIoU](../ultralytics/utils/loss_plugins/aiou_inner_loss.py#L172) · `RTDETRDetectionLossAInnerIoU(*args, inner_ratio=1.25, **kwargs)` · `_get_loss_bbox` 由本类实现。

#### YAML-086

**ASIoUInnerIoU** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-ASIoUInnerIoU.yaml)

- **设计与用途。** ASIoU（自适应协同 IoU, Pattern Recognition Letters 2026：scale=0.3 尺度自适应系数 + gamma=0.7 质量调制系数）+ Inner 辅助框 1.25——论文第三创新点候选。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** Third innovation point: ASIoU + Inner-IoU -> AS-Inner-IoU / Inner-IoU: Scale both predicted and GT boxes by a ratio (center-fixed) / before computing IoU. ratio > 1 (UAV-DETR default: 1.25) gives softer / gradients for low-IoU predictions; ratio < 1 makes IoU more sensitive

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"asiou_inner"` | — |
| `loss_params.inner_ratio` | — | `1.25` | — |
| `loss_params.scale` | — | `0.3` | — |
| `loss_params.gamma` | — | `0.7` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossASInnerIoU](../ultralytics/utils/loss_plugins/asiou_inner_loss.py#L169) · `RTDETRDetectionLossASInnerIoU(*args, inner_ratio=1.25, scale=0.3, gamma=0.7, **kwargs)` · `_get_loss_bbox` 由本类实现。

#### YAML-087

**BQG-VFL** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-BQG-VFL.yaml)

- **设计与用途。** Brier 式梯度重加权 VFL：只重加权末层匹配行的分类损失，保持质量目标不变——梯度形态改造而非目标改造（质量保持型）。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** Independent loss experiment: original FSV7, standard AIFI and original Decoder. / Reweights ONLY final matching classification rows. No BlockSparse.

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"bqg_vfl"` | — |
| `loss_params.lambda_max` | — | `0.25` | — |
| `loss_params.warmup_epochs` | — | `30` | — |
| `loss_params.ema_momentum` | — | `0.99` | — |
| `loss_params.eps` | — | `1e-06` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossBQGVFL](../ultralytics/utils/loss_plugins/bqg_vfl_loss.py#L14) · `RTDETRDetectionLossBQGVFL(*args, lambda_max=0.25, warmup_epochs=30, ema_momentum=0.99, eps=1e-06, **kwargs)` · `_get_loss_aux`, `_get_loss_class` 由本类实现。

#### YAML-090

**CrossLayerBoxDistill** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-CrossLayerBoxDistill.yaml)

- **设计与用途。** 晚期双向边蒸馏（常规解码层之间）：350 epoch 配方的前 70 epoch 用原生损失，之后常规层预测的框边缘互相蒸馏（每方向增益可零关闭做消融）。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** Late bidirectional edge distillation between regular decoder predictions. / First 70 epochs use the native loss in the 350-epoch training recipe. / A zero gain disables its corresponding direction for ablation.

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"cross_layer_box_distill"` | — |
| `loss_params.start_fraction` | — | `0.2` | — |
| `loss_params.full_fraction` | — | `0.45` | — |
| `loss_params.final_gain` | — | `1.0` | — |
| `loss_params.intermediate_gain` | — | `0.85` | — |
| `loss_params.student_min_iou` | — | `0.45` | — |
| `loss_params.teacher_iou` | — | `[0.6, 0.78]` | — |
| `loss_params.iou_gap` | — | `[0.025, 0.12]` | — |
| `loss_params.side_floor_px` | — | `8.0` | — |
| `loss_params.huber_beta` | — | `0.15` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossCrossLayerBoxDistill](../ultralytics/utils/loss_plugins/cross_layer_box_distill_loss.py#L14) · `RTDETRDetectionLossCrossLayerBoxDistill(*args, start_fraction=0.2, full_fraction=0.45, final_gain=1.0, intermediate_gain=0.85, student_min_iou=0.45, teacher_iou=(0.6, 0.78), iou_gap=(0.025, 0.12), side_floor_px=8.0, huber_beta=0.15, **kwargs)` · `forward`, `_get_loss` 由本类实现。

#### YAML-091

**DAInterpIoU** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DAInterpIoU.yaml)

- **设计与用途。** D-InterpIoU 主项 + 动态自适应 Inner 辅助框：辅助框缩放比例不再固定，而由当前 IoU（detached）逐样本调度（da_r_min=0.75, da_gamma=1.0）——收敛早期外扩、后期内缩的自适应版 Inner。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** + DA-InterpIoU bbox regression loss (innovation #3) / (Dynamic-Adaptive Inner auxiliary box + Dynamic InterpIoU main term) / loss_name: da_inner_interpiou / alpha = 1 - IoU (per-sample), L = (1-IoU) + (1-IoU(B_a, B_gt))
- **仓库注释中的文献线索。** Main term : Dynamic InterpIoU (Liu & Watanabe, Neurocomputing 2026)

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"da_inner_interpiou"` | — |
| `loss_params.da_r_min` | — | `0.75` | — |
| `loss_params.da_gamma` | — | `1.0` | — |
| `loss_params.dynamic_interp` | — | `true` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossDAInnerInterpIoU](../ultralytics/utils/loss_plugins/da_inner_interpiou_loss.py#L117) · `RTDETRDetectionLossDAInnerInterpIoU(*args, da_r_min=0.75, da_gamma=1.0, dynamic_interp=True, interp_alpha=0.99, **kwargs)` · `_get_loss_bbox` 由本类实现。

#### YAML-102

**DSAW-b1** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-b1.yaml)

- **设计与用途。** 分类支路强度加倍（recall 通道上限探针）
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7 + DSAW-b1 / === DSAW: 强度探针: beta=1.0 ===
- **源码中的文献线索。** 灵感来源: Tiny object detection based on dynamic scale-awareness label

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"dsaw"` | — |
| `loss_params.beta` | — | `1.0` | — |
| `loss_params.alpha` | — | `0.25` | — |
| `loss_params.tau` | — | `0.03125` | — |
| `loss_params.eta_momentum` | — | `0.999` | — |
| `loss_params.q_ema_init` | — | `0.5` | — |
| `loss_params.dynamic_eta` | — | `true` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossDSAW](../ultralytics/utils/loss_plugins/dsaw_loss.py#L35) · `RTDETRDetectionLossDSAW(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, beta=0.5, alpha=0.25, tau=0.03125, eta_momentum=0.999, q_ema_init=0.5, dynamic_eta=True, **kw)` · `_get_loss` 由本类实现。

#### YAML-103

**DSAW-CandidateFocus** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-CandidateFocus.yaml)

- **设计与用途。** v4 + 候选聚焦监督（VisDrone 640px 专项）：监督预算向高竞争候选集中。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** FSV7 with DSAW-v4 and candidate-focused supervision for VisDrone at 640 px. / Each gain can be set to 0 for an ablation. All zeros recover DSAW-v4. / The first boundary counts the completed epochs before a ramp starts.

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"dsaw_candidate_focus"` | — |
| `loss_params.beta` | — | `0.5` | — |
| `loss_params.alpha` | — | `0.25` | — |
| `loss_params.alpha_l1` | — | `0.25` | — |
| `loss_params.alpha_iou` | — | `0.0` | — |
| `loss_params.tau` | — | `0.03125` | — |
| `loss_params.eta_momentum` | — | `0.999` | — |
| `loss_params.q_ema_init` | — | `0.5` | — |
| `loss_params.dynamic_eta` | — | `true` | — |
| `loss_params.lam_pow` | — | `2.0` | — |
| `loss_params.dynamic_geo` | — | `true` | — |
| `loss_params.blend_center` | — | `0.45` | — |
| `loss_params.blend_temp` | — | `0.05` | — |
| `loss_params.inner_ratio` | — | `0.8` | — |
| `loss_params.dynamic_interp` | — | `true` | — |
| `loss_params.interp_alpha` | — | `0.99` | — |
| `loss_params.candidate_gain` | — | `0.65` | — |
| `loss_params.focus_gain` | — | `0.16` | — |
| `loss_params.rank_gain` | — | `0.3` | — |
| `loss_params.geometry_epochs` | — | `[8, 28]` | — |
| `loss_params.rank_epochs` | — | `[24, 48]` | — |
| `loss_params.candidate_fade_epochs` | — | `[160, 220]` | — |
| `loss_params.focus_iou` | — | `[0.55, 0.9]` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossDSAWCandidateFocus](../ultralytics/utils/loss_plugins/dsaw_candidate_focus_loss.py#L19) · `RTDETRDetectionLossDSAWCandidateFocus(*args, candidate_gain=0.65, focus_gain=0.16, rank_gain=0.3, geometry_epochs=(8, 28), rank_epochs=(24, 48), candidate_fade_epochs=(160, 220), focus_iou=(0.55, 0.9), **kwargs)` · `_get_loss`, `forward` 由本类实现。

#### YAML-104

**DSAW-cls** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-cls.yaml)

- **设计与用途。** 关几何支路，纯分类放大
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7 + DSAW-cls / === DSAW: 消融②: 仅分类放大 (alpha=0) ===
- **源码中的文献线索。** 灵感来源: Tiny object detection based on dynamic scale-awareness label

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"dsaw"` | — |
| `loss_params.beta` | — | `0.5` | — |
| `loss_params.alpha` | — | `0.0` | — |
| `loss_params.tau` | — | `0.03125` | — |
| `loss_params.eta_momentum` | — | `0.999` | — |
| `loss_params.q_ema_init` | — | `0.5` | — |
| `loss_params.dynamic_eta` | — | `true` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossDSAW](../ultralytics/utils/loss_plugins/dsaw_loss.py#L35) · `RTDETRDetectionLossDSAW(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, beta=0.5, alpha=0.25, tau=0.03125, eta_momentum=0.999, q_ema_init=0.5, dynamic_eta=True, **kw)` · `_get_loss` 由本类实现。

#### YAML-105

**DSAW-geo** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-geo.yaml)

- **设计与用途。** 关分类支路，纯几何温和化
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7 + DSAW-geo / === DSAW: 消融③: 仅几何温和化 (beta=0) ===
- **源码中的文献线索。** 灵感来源: Tiny object detection based on dynamic scale-awareness label

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"dsaw"` | — |
| `loss_params.beta` | — | `0.0` | — |
| `loss_params.alpha` | — | `0.25` | — |
| `loss_params.tau` | — | `0.03125` | — |
| `loss_params.eta_momentum` | — | `0.999` | — |
| `loss_params.q_ema_init` | — | `0.5` | — |
| `loss_params.dynamic_eta` | — | `true` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossDSAW](../ultralytics/utils/loss_plugins/dsaw_loss.py#L35) · `RTDETRDetectionLossDSAW(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, beta=0.5, alpha=0.25, tau=0.03125, eta_momentum=0.999, q_ema_init=0.5, dynamic_eta=True, **kw)` · `_get_loss` 由本类实现。

#### YAML-106

**DSAW-static** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-static.yaml)

- **设计与用途。** eta 恒 1（动态→静态权重消融，隔离"动态"贡献）
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7 + DSAW-static / === DSAW: 消融⑤: 静态权重 (去动态eta, DCNet动态原则消融) ===
- **源码中的文献线索。** 灵感来源: Tiny object detection based on dynamic scale-awareness label

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"dsaw"` | — |
| `loss_params.beta` | — | `0.5` | — |
| `loss_params.alpha` | — | `0.25` | — |
| `loss_params.tau` | — | `0.03125` | — |
| `loss_params.eta_momentum` | — | `0.999` | — |
| `loss_params.q_ema_init` | — | `0.5` | — |
| `loss_params.dynamic_eta` | — | `false` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossDSAW](../ultralytics/utils/loss_plugins/dsaw_loss.py#L35) · `RTDETRDetectionLossDSAW(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, beta=0.5, alpha=0.25, tau=0.03125, eta_momentum=0.999, q_ema_init=0.5, dynamic_eta=True, **kw)` · `_get_loss` 由本类实现。

#### YAML-107

**DSAW-v2** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v2.yaml)

- **设计与用途。** 聚焦尺度因子 + 动态几何退火：尺度因子改 lam²（小目标端更陡），几何支路权重随训练动态退火。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7 + DSAW-v2 / Clean loss-only ablation: architecture is identical to the DSAW experiment; / Only the loss is changed; no additional AIFI module is enabled. / === DSAW-v2: focused scale factor (lam^2) + dynamic geometry annealing ===

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"dsaw_v2"` | — |
| `loss_params.beta` | — | `0.5` | Positive-sample classification boost strength. |
| `loss_params.alpha` | — | `0.25` | Geometry softening strength. |
| `loss_params.tau` | — | `0.03125` | Normalized scale threshold; larger boxes have lam=0. |
| `loss_params.eta_momentum` | — | `0.999` | EMA momentum for matched-IoU quality. |
| `loss_params.q_ema_init` | — | `0.5` | Initial matched-IoU EMA value. |
| `loss_params.dynamic_eta` | — | `true` | If true, eta=1-q_ema decays during training. |
| `loss_params.lam_pow` | — | `2.0` | Power applied to the scale factor. 2.0 focuses |
| `loss_params.dynamic_geo` | — | `true` | If true, geometry softening is also annealed by |

**实现入口与构造签名**

- [RTDETRDetectionLossDSAWV2](../ultralytics/utils/loss_plugins/dsaw_v2_loss.py#L30) · `RTDETRDetectionLossDSAWV2(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, beta=0.5, alpha=0.25, tau=0.03125, eta_momentum=0.999, q_ema_init=0.5, dynamic_eta=True, lam_pow=2.0, dynamic_geo=True, **kw)` · `_get_loss` 由本类实现。

#### YAML-108

**DSAW-v4-Edge** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v4-Edge.yaml)

- **设计与用途。** v4 + 门控四边损失（最后一层常规解码层）：框四条边各对一路有门控的惩罚。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** DSAWv4 group B: add a gated four-edge loss on the final regular decoder layer.

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"dsaw_v4_edge"` | — |
| `loss_params.beta` | — | `0.5` | — |
| `loss_params.alpha` | — | `0.25` | — |
| `loss_params.alpha_l1` | — | `0.25` | — |
| `loss_params.alpha_iou` | — | `0.0` | — |
| `loss_params.tau` | — | `0.03125` | — |
| `loss_params.eta_momentum` | — | `0.999` | — |
| `loss_params.q_ema_init` | — | `0.5` | — |
| `loss_params.dynamic_eta` | — | `true` | — |
| `loss_params.lam_pow` | — | `2.0` | — |
| `loss_params.dynamic_geo` | — | `true` | — |
| `loss_params.blend_center` | — | `0.45` | — |
| `loss_params.blend_temp` | — | `0.05` | — |
| `loss_params.inner_ratio` | — | `0.8` | — |
| `loss_params.dynamic_interp` | — | `true` | — |
| `loss_params.interp_alpha` | — | `0.99` | — |
| `loss_params.edge_gain` | — | `0.7` | — |
| `loss_params.edge_beta` | — | `0.05` | — |
| `loss_params.edge_size_max` | — | `32.0` | — |
| `loss_params.edge_short_min` | — | `8.0` | — |
| `loss_params.edge_short_max` | — | `16.0` | — |
| `loss_params.edge_iou_min` | — | `0.6` | — |
| `loss_params.edge_iou_max` | — | `0.85` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossDSAWV4Edge](../ultralytics/utils/loss_plugins/dsaw_v4_edge_loss.py#L13) · `RTDETRDetectionLossDSAWV4Edge(*args, edge_gain=0.7, edge_beta=0.05, edge_size_max=32.0, edge_short_min=8.0, edge_short_max=16.0, edge_iou_min=0.6, edge_iou_max=0.85, **kwargs)` · `forward`, `_get_loss` 由本类实现。

#### YAML-109

**DSAW-v4-GIoU** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v4-GIoU.yaml)

- **设计与用途。** v4 消融：保留正样本 VFL 增益与解耦 L1，几何度量全换纯 GIoU（隔离"混合几何"本身的贡献）。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** DSAW-v4-GIoU: retain v4 positive VFL boost and decoupled L1 weighting. / Replace only the geometry metric with pure GIoU on all original branches. / FSV7 architecture and Hungarian matcher are unchanged.

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"dsaw_v4_giou"` | — |
| `loss_params.beta` | — | `0.5` | — |
| `loss_params.alpha` | — | `0.25` | — |
| `loss_params.alpha_l1` | — | `0.25` | — |
| `loss_params.alpha_iou` | — | `0.0` | — |
| `loss_params.tau` | — | `0.03125` | — |
| `loss_params.eta_momentum` | — | `0.999` | — |
| `loss_params.q_ema_init` | — | `0.5` | — |
| `loss_params.dynamic_eta` | — | `true` | — |
| `loss_params.lam_pow` | — | `2.0` | — |
| `loss_params.dynamic_geo` | — | `true` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossDSAWV4GIoU](../ultralytics/utils/loss_plugins/dsaw_v4_giou_loss.py#L11) · 构造参数由父类继承。

#### YAML-110

**DSAW-v4-IoUOnly-TCR-RankOnly** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v4-IoUOnly-TCR-RankOnly.yaml)

- **设计与用途。** 上一行的只排序消融：框修正关闭。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** FSV7 + DSAWv4-IoUOnly + TCR on final regular queries. / Score ranking only; box correction is disabled.

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"dsaw_v4_iou_only_tcr"` | — |
| `loss_params.beta` | — | `0.0` | — |
| `loss_params.alpha` | — | `0.0` | — |
| `loss_params.alpha_l1` | — | `0.0` | — |
| `loss_params.alpha_iou` | — | `0.0` | — |
| `loss_params.tau` | — | `0.03125` | — |
| `loss_params.eta_momentum` | — | `0.999` | — |
| `loss_params.q_ema_init` | — | `0.5` | — |
| `loss_params.dynamic_eta` | — | `true` | — |
| `loss_params.lam_pow` | — | `2.0` | — |
| `loss_params.dynamic_geo` | — | `true` | — |
| `loss_params.blend_center` | — | `0.45` | — |
| `loss_params.blend_temp` | — | `0.05` | — |
| `loss_params.inner_ratio` | — | `0.8` | — |
| `loss_params.dynamic_interp` | — | `true` | — |
| `loss_params.interp_alpha` | — | `0.99` | — |
| `loss_params.rank_gain` | — | `0.25` | — |
| `loss_params.cross_gain` | — | `0.0` | — |
| `loss_params.start_epoch` | — | `15` | — |
| `loss_params.full_epoch` | — | `30` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossDSAWV4IoUOnlyTCR](../ultralytics/utils/loss_plugins/dsaw_v8_tcr_loss.py#L223) · 构造参数由父类继承。

#### YAML-111

**DSAW-v4-IoUOnly-TCR** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v4-IoUOnly-TCR.yaml)

- **设计与用途。** 上一行 + TCR（分数排序 + 近阈值框修正，末层常规 query）。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** FSV7 + DSAWv4-IoUOnly + TCR on final regular queries. / Score ranking and near-threshold box correction.

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"dsaw_v4_iou_only_tcr"` | — |
| `loss_params.beta` | — | `0.0` | — |
| `loss_params.alpha` | — | `0.0` | — |
| `loss_params.alpha_l1` | — | `0.0` | — |
| `loss_params.alpha_iou` | — | `0.0` | — |
| `loss_params.tau` | — | `0.03125` | — |
| `loss_params.eta_momentum` | — | `0.999` | — |
| `loss_params.q_ema_init` | — | `0.5` | — |
| `loss_params.dynamic_eta` | — | `true` | — |
| `loss_params.lam_pow` | — | `2.0` | — |
| `loss_params.dynamic_geo` | — | `true` | — |
| `loss_params.blend_center` | — | `0.45` | — |
| `loss_params.blend_temp` | — | `0.05` | — |
| `loss_params.inner_ratio` | — | `0.8` | — |
| `loss_params.dynamic_interp` | — | `true` | — |
| `loss_params.interp_alpha` | — | `0.99` | — |
| `loss_params.rank_gain` | — | `0.25` | — |
| `loss_params.cross_gain` | — | `0.5` | — |
| `loss_params.start_epoch` | — | `15` | — |
| `loss_params.full_epoch` | — | `30` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossDSAWV4IoUOnlyTCR](../ultralytics/utils/loss_plugins/dsaw_v8_tcr_loss.py#L223) · 构造参数由父类继承。

#### YAML-112

**DSAW-v4-IoUOnly** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v4-IoUOnly.yaml)

- **设计与用途。** v4 消融：beta=0 关 VFL 增益、alpha_l1=0 回纯 L1，只留 GIoU/InnerInterpIoU 混合。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** DSAWv4 ablation: retain only the original GIoU / InnerInterpIoU blend. / beta=0 disables extra positive VFL weighting; alpha_l1=0 restores plain L1. / alpha is the legacy L1 fallback. alpha_iou stays 0, as in the original v4. / The matcher, architecture and original v4 IoU blend are unchanged.

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"dsaw_v4_iou_only"` | — |
| `loss_params.beta` | — | `0.0` | — |
| `loss_params.alpha` | — | `0.0` | — |
| `loss_params.alpha_l1` | — | `0.0` | — |
| `loss_params.alpha_iou` | — | `0.0` | — |
| `loss_params.tau` | — | `0.03125` | — |
| `loss_params.eta_momentum` | — | `0.999` | — |
| `loss_params.q_ema_init` | — | `0.5` | — |
| `loss_params.dynamic_eta` | — | `true` | — |
| `loss_params.lam_pow` | — | `2.0` | — |
| `loss_params.dynamic_geo` | — | `true` | — |
| `loss_params.blend_center` | — | `0.45` | — |
| `loss_params.blend_temp` | — | `0.05` | — |
| `loss_params.inner_ratio` | — | `0.8` | — |
| `loss_params.dynamic_interp` | — | `true` | — |
| `loss_params.interp_alpha` | — | `0.99` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossDSAWV4IoUOnly](../ultralytics/utils/loss_plugins/dsaw_v4_iou_only_loss.py#L6) · `RTDETRDetectionLossDSAWV4IoUOnly(*args, beta=0.0, alpha=0.0, alpha_l1=0.0, alpha_iou=0.0, **kwargs)`

#### YAML-113

**DSAW-v4** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v4.yaml)

- **设计与用途。** **分段几何 + 解耦权重**（v4 基座，后续版本的公共损失分支）：`mu = sigmoid((IoU−blend_center)/blend_temp)` 门控 `L_geo = mu·(1−GIoU) + (1−mu)·InnerInterpIoU`——低 IoU 对用 InnerInterpIoU 强拉（保 recall）、高 IoU 对用 GIoU 干净精修（修 P/mAP50-95）；L1 分支用 alpha_l1 软化（防恒定梯度过冲），IoU 分支不软化（本身尺度自适应，alpha_iou=0）。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7 + DSAW-v4 / Clean loss-only combination: DSAW-v2 weighting + Inner-InterpIoU geometry. / Architecture remains standard AIFI; no AIFI_BlockSparse is used. / Clean loss-only ablation: architecture is identical to the DSAW experiment;

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"dsaw_v4"` | — |
| `loss_params.beta` | — | `0.5` | DSAW positive-sample classification boost strength. |
| `loss_params.alpha` | — | `0.25` | Legacy single geometry softening strength; used as the |
| `loss_params.alpha_l1` | — | `0.25` | Softening for the L1 branch. None -> alpha. |
| `loss_params.alpha_iou` | — | `0.0` | Softening for the IoU branch. Default 0 (off). |
| `loss_params.tau` | — | `0.03125` | Normalized scale threshold (larger boxes get lam=0). |
| `loss_params.eta_momentum` | — | `0.999` | EMA momentum for matched-IoU quality. |
| `loss_params.q_ema_init` | — | `0.5` | Initial matched-IoU EMA value. |
| `loss_params.dynamic_eta` | — | `true` | If true, eta = 1 - q_ema decays during training. |
| `loss_params.lam_pow` | — | `2.0` | Power applied to the scale factor. |
| `loss_params.dynamic_geo` | — | `true` | If true, both softening factors anneal with eta. |
| `loss_params.blend_center` | — | `0.45` | Matched-IoU switch point of the GIoU/Inner blend. |
| `loss_params.blend_temp` | — | `0.05` | Sigmoid temperature of the blend (smoothness). |
| `loss_params.inner_ratio` | — | `0.8` | Inner-InterpIoU auxiliary-box ratio. |
| `loss_params.dynamic_interp` | — | `true` | Per-sample dynamic interpolation alpha. |
| `loss_params.interp_alpha` | — | `0.99` | Static interpolation alpha when dynamic_interp |

**实现入口与构造签名**

- [RTDETRDetectionLossDSAWV4](../ultralytics/utils/loss_plugins/dsaw_v4_loss.py#L39) · `RTDETRDetectionLossDSAWV4(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, beta=0.5, alpha=0.25, tau=0.03125, eta_momentum=0.999, q_ema_init=0.5, dynamic_eta=True, lam_pow=2.0, dynamic_geo=True, alpha_l1=None, alpha_iou=0.0, blend_center=0.45, blend_temp=0.05, inner_ratio=0.8, dynamic_interp=True, interp_alpha=0.99, **kw)` · `_get_loss` 由本类实现。

#### YAML-114

**DSAW-v5** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v5.yaml)

- **设计与用途。** 匹配端尺度感知干预：唯一动匈牙利匹配的版本——cost_giou 换 (1−w_nwd·lam_j)·GIoU + (w_nwd·lam_j)·NWD（lam_j 与损失侧同门），"谁被分配"对微小目标偏向 NWD 尺；损失分支原样继承 v4。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7 + DSAW-v5 / Clean loss-only combination: DSAW-v2 weighting + Inner-InterpIoU geometry. / Architecture remains standard AIFI; no AIFI_BlockSparse is used. / Clean loss-only ablation: architecture is identical to the DSAW experiment;

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"dsaw_v5"` | — |
| `loss_params.beta` | — | `0.5` | — |
| `loss_params.alpha` | — | `0.25` | — |
| `loss_params.alpha_l1` | — | `0.25` | — |
| `loss_params.alpha_iou` | — | `0.0` | — |
| `loss_params.tau` | — | `0.03125` | — |
| `loss_params.eta_momentum` | — | `0.999` | — |
| `loss_params.q_ema_init` | — | `0.5` | — |
| `loss_params.dynamic_eta` | — | `true` | — |
| `loss_params.lam_pow` | — | `2.0` | — |
| `loss_params.dynamic_geo` | — | `true` | — |
| `loss_params.blend_center` | — | `0.45` | — |
| `loss_params.blend_temp` | — | `0.05` | — |
| `loss_params.inner_ratio` | — | `0.8` | — |
| `loss_params.dynamic_interp` | — | `true` | — |
| `loss_params.interp_alpha` | — | `0.99` | — |
| `loss_params.nwd_const` | — | `0.02` | Wasserstein constant for normalized coordinates. |
| `loss_params.nwd_weight` | — | `1.0` | Max NWD blend strength (1.0 = SR-MAL style full |

**实现入口与构造签名**

- [RTDETRDetectionLossDSAWV5](../ultralytics/utils/loss_plugins/dsaw_v5_loss.py#L129) · `RTDETRDetectionLossDSAWV5(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, beta=0.5, alpha=0.25, tau=0.03125, eta_momentum=0.999, q_ema_init=0.5, dynamic_eta=True, lam_pow=2.0, dynamic_geo=True, alpha_l1=None, alpha_iou=0.0, blend_center=0.45, blend_temp=0.05, inner_ratio=0.8, dynamic_interp=True, interp_alpha=0.99, nwd_const=0.02, nwd_weight=1.0, **kw)`

#### YAML-115

**DSAW-v6** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v6.yaml)

- **设计与用途。** v4 损失（逐位一致）+ 课程式无重叠门 NWD 匹配器：lam_j 用 matcher_tau/lambda_pow 独立超参，eta_t=1−q_ema（单迭代延迟 ~1000 iter EMA），gate_ij=1[IoU<overlap_thresh] 只对尚无重叠的配对注入 NWD。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** RT-DETR with DSAWACGAv5-P2SPDOKMFSV7 + DSAW-v6 / === DSAW-v6: v4 loss + curricula no-overlap-gated NWD matcher === / Loss branch (inherited from v4, bit-exact): / - Segmented geometry: mu-gated GIoU/InnerInterpIoU blend

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"dsaw_v6"` | — |
| `loss_params.beta` | — | `0.5` | — |
| `loss_params.alpha` | — | `0.25` | — |
| `loss_params.alpha_l1` | — | `0.25` | — |
| `loss_params.alpha_iou` | — | `0.0` | — |
| `loss_params.tau` | — | `0.03125` | — |
| `loss_params.eta_momentum` | — | `0.999` | — |
| `loss_params.q_ema_init` | — | `0.5` | — |
| `loss_params.dynamic_eta` | — | `true` | — |
| `loss_params.lam_pow` | — | `2.0` | — |
| `loss_params.dynamic_geo` | — | `true` | — |
| `loss_params.blend_center` | — | `0.45` | — |
| `loss_params.blend_temp` | — | `0.05` | — |
| `loss_params.inner_ratio` | — | `0.8` | — |
| `loss_params.dynamic_interp` | — | `true` | — |
| `loss_params.interp_alpha` | — | `0.99` | — |
| `loss_params.nwd_const` | — | `0.02` | Wasserstein constant for normalized coordinates. |
| `loss_params.nwd_weight` | — | `0.5` | Max NWD blend strength at lam=1, eta=1, gate=1. |
| `loss_params.overlap_thresh` | — | `0.1` | Pairs with plain IoU >= this keep pure GIoU. |
| `loss_params.matcher_tau` | — | `0.03125` | Matcher-side scale threshold. None -> |
| `loss_params.matcher_lam_pow` | — | `1.0` | Matcher-side focus power. 1.0 = linear |

**实现入口与构造签名**

- [RTDETRDetectionLossDSAWV6](../ultralytics/utils/loss_plugins/dsaw_v6_loss.py#L153) · `RTDETRDetectionLossDSAWV6(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, beta=0.5, alpha=0.25, tau=0.03125, eta_momentum=0.999, q_ema_init=0.5, dynamic_eta=True, lam_pow=2.0, dynamic_geo=True, alpha_l1=None, alpha_iou=0.0, blend_center=0.45, blend_temp=0.05, inner_ratio=0.8, dynamic_interp=True, interp_alpha=0.99, nwd_const=0.02, nwd_weight=0.5, overlap_thresh=0.1, matcher_tau=None, matcher_lam_pow=1.0, **kw)` · `_get_loss` 由本类实现。

#### YAML-116

**DSAW-v7** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v7.yaml)

- **设计与用途。** v6 匹配器 + 质量门控预热：课程强度再乘匹配质量 EMA 门——先让模型学会常规匹配、再逐步放行 NWD 干预。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** RT-DETR with DSAWACGAv5-P2SPDOKMFSV7 + DSAW-v7 / === DSAW-v7: v6 matcher + quality-gated warmup (v4 loss, bit-exact) === / Loss branch (inherited from v4 via v6, bit-exact): / - Segmented geometry: mu-gated GIoU/InnerInterpIoU blend

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"dsaw_v7"` | — |
| `loss_params.beta` | — | `0.5` | — |
| `loss_params.alpha` | — | `0.25` | — |
| `loss_params.alpha_l1` | — | `0.25` | — |
| `loss_params.alpha_iou` | — | `0.0` | — |
| `loss_params.tau` | — | `0.03125` | — |
| `loss_params.eta_momentum` | — | `0.999` | — |
| `loss_params.q_ema_init` | — | `0.5` | — |
| `loss_params.dynamic_eta` | — | `true` | — |
| `loss_params.lam_pow` | — | `2.0` | — |
| `loss_params.dynamic_geo` | — | `true` | — |
| `loss_params.blend_center` | — | `0.45` | — |
| `loss_params.blend_temp` | — | `0.05` | — |
| `loss_params.inner_ratio` | — | `0.8` | — |
| `loss_params.dynamic_interp` | — | `true` | — |
| `loss_params.interp_alpha` | — | `0.99` | — |
| `loss_params.nwd_const` | — | `0.02` | — |
| `loss_params.nwd_weight` | — | `0.5` | — |
| `loss_params.overlap_thresh` | — | `0.1` | — |
| `loss_params.matcher_tau` | — | `0.03125` | — |
| `loss_params.matcher_lam_pow` | — | `1.0` | — |
| `loss_params.q_warmup` | — | `0.2` | Quality threshold (mean assigned-IoU) where the |
| `loss_params.warmup_pow` | — | `1.0` | Ramp sharpness. 0 disables (bit-exact v6); |
| `loss_params.warmup_momentum` | — | `0.999` | EMA momentum for the matcher-side |

**实现入口与构造签名**

- [RTDETRDetectionLossDSAWV7](../ultralytics/utils/loss_plugins/dsaw_v7_loss.py#L193) · `RTDETRDetectionLossDSAWV7(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, beta=0.5, alpha=0.25, tau=0.03125, eta_momentum=0.999, q_ema_init=0.5, dynamic_eta=True, lam_pow=2.0, dynamic_geo=True, alpha_l1=None, alpha_iou=0.0, blend_center=0.45, blend_temp=0.05, inner_ratio=0.8, dynamic_interp=True, interp_alpha=0.99, nwd_const=0.02, nwd_weight=0.5, overlap_thresh=0.1, matcher_tau=None, matcher_lam_pow=1.0, q_warmup=0.2, warmup_pow=1.0, warmup_momentum=0.999, **kw)`

#### YAML-117

**DSAW-v8-TCR-RankOnly** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v8-TCR-RankOnly.yaml)

- **设计与用途。** 只排序消融（修正关闭）。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7 + DSAW-v8-TCR-RankOnly / Rank-only ablation: same DSAWv4 base and rank loss as full TCR. / Loss-only change: preserve the v4 Hungarian matcher and the standard FSV7 architecture. / Epochs 1-15: DSAWv4 only. Epochs 16-30: ramp TCR to full weight.

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"dsaw_v8_tcr"` | — |
| `loss_params.beta` | — | `0.5` | — |
| `loss_params.alpha` | — | `0.25` | — |
| `loss_params.alpha_l1` | — | `0.25` | — |
| `loss_params.alpha_iou` | — | `0.0` | — |
| `loss_params.tau` | — | `0.03125` | — |
| `loss_params.eta_momentum` | — | `0.999` | — |
| `loss_params.q_ema_init` | — | `0.5` | — |
| `loss_params.dynamic_eta` | — | `true` | — |
| `loss_params.lam_pow` | — | `2.0` | — |
| `loss_params.dynamic_geo` | — | `true` | — |
| `loss_params.blend_center` | — | `0.45` | — |
| `loss_params.blend_temp` | — | `0.05` | — |
| `loss_params.inner_ratio` | — | `0.8` | — |
| `loss_params.dynamic_interp` | — | `true` | — |
| `loss_params.interp_alpha` | — | `0.99` | — |
| `loss_params.rank_gain` | — | `0.25` | — |
| `loss_params.cross_gain` | — | `0.0` | — |
| `loss_params.start_epoch` | — | `15` | — |
| `loss_params.full_epoch` | — | `30` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossDSAWV8TCR](../ultralytics/utils/loss_plugins/dsaw_v8_tcr_loss.py#L219) · 构造参数由父类继承。

#### YAML-118

**DSAW-v8-TCR** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW-v8-TCR.yaml)

- **设计与用途。** 完整 TCR：排序违例惩罚 + 近阈值匹配框修正（保 v4 匹配器与 FSV7 架构）。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7 + DSAW-v8-TCR / Full loss: rank violations and correct near-threshold matched boxes. / Loss-only change: preserve the v4 Hungarian matcher and the standard FSV7 architecture. / Epochs 1-15: DSAWv4 only. Epochs 16-30: ramp TCR to full weight.

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"dsaw_v8_tcr"` | — |
| `loss_params.beta` | — | `0.5` | — |
| `loss_params.alpha` | — | `0.25` | — |
| `loss_params.alpha_l1` | — | `0.25` | — |
| `loss_params.alpha_iou` | — | `0.0` | — |
| `loss_params.tau` | — | `0.03125` | — |
| `loss_params.eta_momentum` | — | `0.999` | — |
| `loss_params.q_ema_init` | — | `0.5` | — |
| `loss_params.dynamic_eta` | — | `true` | — |
| `loss_params.lam_pow` | — | `2.0` | — |
| `loss_params.dynamic_geo` | — | `true` | — |
| `loss_params.blend_center` | — | `0.45` | — |
| `loss_params.blend_temp` | — | `0.05` | — |
| `loss_params.inner_ratio` | — | `0.8` | — |
| `loss_params.dynamic_interp` | — | `true` | — |
| `loss_params.interp_alpha` | — | `0.99` | — |
| `loss_params.rank_gain` | — | `0.25` | — |
| `loss_params.cross_gain` | — | `0.5` | — |
| `loss_params.start_epoch` | — | `15` | — |
| `loss_params.full_epoch` | — | `30` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossDSAWV8TCR](../ultralytics/utils/loss_plugins/dsaw_v8_tcr_loss.py#L219) · 构造参数由父类继承。

#### YAML-119

**DSAW** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DSAW.yaml)

- **设计与用途。** 完整版（双支路 + 动态 eta）
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7 + DSAW / === DSAW: 完整: beta=0.5, alpha=0.25, tau=1/32, 动态eta ===
- **源码中的文献线索。** 灵感来源: Tiny object detection based on dynamic scale-awareness label

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"dsaw"` | — |
| `loss_params.beta` | — | `0.5` | — |
| `loss_params.alpha` | — | `0.25` | — |
| `loss_params.tau` | — | `0.03125` | — |
| `loss_params.eta_momentum` | — | `0.999` | — |
| `loss_params.q_ema_init` | — | `0.5` | — |
| `loss_params.dynamic_eta` | — | `true` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossDSAW](../ultralytics/utils/loss_plugins/dsaw_loss.py#L35) · `RTDETRDetectionLossDSAW(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, beta=0.5, alpha=0.25, tau=0.03125, eta_momentum=0.999, q_ema_init=0.5, dynamic_eta=True, **kw)` · `_get_loss` 由本类实现。

#### YAML-120

**FocalerInterpIoU** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-FocalerInterpIoU.yaml)

- **设计与用途。** D-InterpIoU 主项 + Focaler 区间映射（arXiv 2401.10525，经 CAEM-DETR TGRS 2025 用于航拍小目标）：把 IoU 线性重映射到 [d=0.35, u=0.80] 区间，聚焦难样本、抑制已收敛样本梯度。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** + Focaler-InterpIoU bbox regression loss (innovation #3) / loss_name: focaler_interpiou / alpha = 1 - IoU (per-sample), L = (1-IoU) + (1-IoU(B_a, B_gt)) / Aux term : Focaler interval mapping, L = L_main + IoU - IoU_focaler
- **仓库注释中的文献线索。** Main term : Dynamic InterpIoU (Liu & Watanabe, Neurocomputing 2026) / (Focaler-IoU arXiv 2401.10525; RT-DETR small-target use in / CAEM-DETR, IEEE TGRS 2025)

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"focaler_interpiou"` | — |
| `loss_params.focaler_d` | — | `0.35` | — |
| `loss_params.focaler_u` | — | `0.8` | — |
| `loss_params.dynamic_interp` | — | `true` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossFocalerInterpIoU](../ultralytics/utils/loss_plugins/focaler_interpiou_loss.py#L95) · `RTDETRDetectionLossFocalerInterpIoU(*args, focaler_d=0.35, focaler_u=0.8, dynamic_interp=True, interp_alpha=0.99, **kwargs)` · `_get_loss_bbox` 由本类实现。

#### YAML-122

**GBC** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-GBC.yaml)

- **设计与用途。** Grid-to-Budget Coverage：在 Top-K 截断之前训练原生 proposal 头——网格级覆盖率监督，让"值得进 top-300 的候选"先被训出来；AIFI/解码器/query 数/匹配/推理选择全不动。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** Original FSV7 architecture + GBC loss on the encoder proposal pool. / No changes to AIFI, decoder, query count, matching or inference selection.

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"gbc"` | — |
| `loss_params.enabled` | — | `true` | — |
| `loss_params.geom_gain` | — | `0.75` | — |
| `loss_params.slot_gain` | — | `0.5` | — |
| `loss_params.start_epoch` | — | `5` | — |
| `loss_params.full_epoch` | — | `15` | — |
| `loss_params.box_chunk` | — | `1024` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossGBC](../ultralytics/utils/loss_plugins/gbc_loss.py#L36) · `RTDETRDetectionLossGBC(nc=80, enabled=True, geom_gain=0.75, slot_gain=0.5, start_epoch=5, full_epoch=15, box_chunk=1024, use_vfl=True, **kwargs)` · `forward` 由本类实现。

#### YAML-123

**GCD-IoUScale** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-GCD-IoUScale.yaml)

- **设计与用途。** IoU 自适应加权 GCD：每个匹配框低 IoU 时 1×、随 IoU 线性爬升到 2×——收敛后期才加压的精修调度。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** Per matched box: 1x at low IoU, linear ramp to 2x for refinement.

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"gcd_iou_scale"` | — |
| `loss_params.iou_low` | — | `0.55` | — |
| `loss_params.iou_high` | — | `0.8` | — |
| `loss_params.max_scale` | — | `2.0` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossGCDIoUScale](../ultralytics/utils/loss_plugins/gcd_iou_scale_loss.py#L10) · `RTDETRDetectionLossGCDIoUScale(*args, iou_low=0.55, iou_high=0.8, max_scale=2.0, **kwargs)`

#### YAML-124

**GCD-X2** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-GCD-X2.yaml)

- **设计与用途。** GCD 几何 ×2（整体加倍消融端）。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** Replace the matched-box GIoU loss with twice the original GCD geometry loss.

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"gcd_x2"` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossGCDX2](../ultralytics/utils/loss_plugins/gcd_x2_loss.py#L4) · 构造参数由父类继承。

#### YAML-125

**GCD** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-GCD.yaml)

- **设计与用途。** GCD 几何损失（IEEE GRSL 2025）标准版：直接替换匹配框的 GIoU 回归项。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** Replace the matched-box GIoU loss with IEEE GRSL 2025 standard GCD.

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"gcd"` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossGCD](../ultralytics/utils/loss_plugins/gcd_loss.py#L9) · 构造参数由父类继承。 · `_get_loss_bbox` 由本类实现。

#### YAML-130

**InnerInterpIoU** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-InnerInterpIoU.yaml)

- **设计与用途。** D-InterpIoU 主项 + Inner-IoU 辅助框（arXiv 2311.02877）：以 inner_ratio=0.8 的内缩辅助框再算一路 IoU（辅助框 <1 内缩聚焦高 IoU 精修、>1 外扩帮助低 IoU 收敛，本组两向都有实验）。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** + Inner-InterpIoU bbox regression loss (innovation #3) / loss_name: inner_interpiou / alpha = 1 - IoU (per-sample), L = (1-IoU) + (1-IoU(B_a, B_gt)) / Aux term : Inner-IoU auxiliary box, L = L_main + IoU - IoU_inner(ratio)
- **仓库注释中的文献线索。** Main term : Dynamic InterpIoU (Liu & Watanabe, Neurocomputing 2026) / (Zhang et al., Inner-IoU, arXiv 2311.02877)

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"inner_interpiou"` | — |
| `loss_params.inner_ratio` | — | `0.8` | — |
| `loss_params.dynamic_interp` | — | `true` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossInnerInterpIoU](../ultralytics/utils/loss_plugins/inner_interpiou_loss.py#L114) · `RTDETRDetectionLossInnerInterpIoU(*args, inner_ratio=0.8, dynamic_interp=True, interp_alpha=0.99, **kwargs)` · `_get_loss_bbox` 由本类实现。

#### YAML-131

**InnerInterpIoUDSAW3** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-InnerInterpIoUDSAW3.yaml)

- **设计与用途。** DSAW-v2 分类加权 + Inner-InterpIoU 几何的干净组合（损失-only，标准 AIFI）——DSAW 演进线的几何侧对照锚点。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7 + InnerInterpIoU-DSAW3 / Clean loss-only combination: DSAW-v2 weighting + Inner-InterpIoU geometry. / Architecture remains standard AIFI; no AIFI_BlockSparse is used. / Clean loss-only ablation: architecture is identical to the DSAW experiment;

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"inner_interpiou_dsaw3"` | — |
| `loss_params.beta` | — | `0.5` | DSAW-v2 positive-sample classification boost strength. |
| `loss_params.alpha` | — | `0.25` | DSAW-v2 geometry softening strength. |
| `loss_params.tau` | — | `0.03125` | DSAW-v2 normalized scale threshold. |
| `loss_params.eta_momentum` | — | `0.999` | EMA momentum for matched-IoU quality. |
| `loss_params.q_ema_init` | — | `0.5` | Initial matched-IoU EMA value. |
| `loss_params.dynamic_eta` | — | `true` | If true, eta=1-q_ema decays during training. |
| `loss_params.lam_pow` | — | `2.0` | Power applied to the DSAW-v2 scale factor. |
| `loss_params.dynamic_geo` | — | `true` | If true, DSAW-v2 geometry softening is annealed. |
| `loss_params.inner_ratio` | — | `0.8` | Inner-InterpIoU auxiliary-box ratio. 0.8 is a |
| `loss_params.dynamic_interp` | — | `true` | Use per-sample dynamic interpolation alpha. |
| `loss_params.interp_alpha` | — | `0.99` | Static interpolation alpha when dynamic_interp |

**实现入口与构造签名**

- [RTDETRDetectionLossInnerInterpIoUDSAW3](../ultralytics/utils/loss_plugins/inner_interpiou_dsaw3_loss.py#L31) · `RTDETRDetectionLossInnerInterpIoUDSAW3(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, beta=0.5, alpha=0.25, tau=0.03125, eta_momentum=0.999, q_ema_init=0.5, dynamic_eta=True, lam_pow=2.0, dynamic_geo=True, inner_ratio=0.8, dynamic_interp=True, interp_alpha=0.99, **kw)`

#### YAML-132

**InnerIoU** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-InnerIoU.yaml)

- **设计与用途。** 标准 Inner-GIoU：IoU 项换 Inner-IoU、保留 GIoU 外接惩罚——Inner 家族的"无修饰"基线（此前 8 个组合版均与其它度量捆绑）。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** Standard Inner-GIoU: replace IoU with Inner-IoU and retain the GIoU enclosure penalty.

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"inner_giou"` | — |
| `loss_params.inner_ratio` | — | `0.9` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossInnerGIoU](../ultralytics/utils/loss_plugins/inner_giou_loss.py#L9) · `RTDETRDetectionLossInnerGIoU(*args, inner_ratio=0.9, **kwargs)` · `_get_loss_bbox` 由本类实现。

#### YAML-133

**InnerMPDIoU** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-InnerMPDIoU.yaml)

- **设计与用途。** MPDIoU（左上/右下角点距离的归一化度量，对小框尺度鲁棒）+ Inner 辅助框（inner_ratio=0.7 内缩），mpdiou_hw=2 为点距归一化因子（来自 UAV-DETR/SFS-DETR 的 Inner-MPDIoU）。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** Inner-MPDIoU = MPDIoU + Inner-IoU (from SFS-DETR / UAV-DETR) / - Instead of center-point distance (like DIoU), directly penalizes the / distances between the top-left and bottom-right corner points: / d1 = (x1_gt - x1_pred)^2 + (y1_gt - y1_pred)^2 (top-left)
- **仓库注释中的文献线索。** MPDIoU (Minimum Point Distance IoU, Ma et al., arXiv 2307.07952):

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"inner_mpdiou"` | — |
| `loss_params.mpdiou_hw` | — | `2` | — |
| `loss_params.inner_ratio` | — | `0.7` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossInnerMPDIoU](../ultralytics/utils/loss_plugins/inner_mpdiou_loss.py#L163) · `RTDETRDetectionLossInnerMPDIoU(*args, mpdiou_hw=2, inner_ratio=0.7, **kwargs)` · `_get_loss_bbox` 由本类实现。

#### YAML-134

**InnerPIoU** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-InnerPIoU.yaml)

- **设计与用途。** Powerful-IoU v1（Neural Networks 2024）：基于 IoU 的非单调聚焦系数（中等质量样本权重最高）+ Inner 辅助框 0.8。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** + Inner-PIoU bbox regression loss (innovation #3) / loss_name: inner_piou / Main term : Powerful-IoU v1 (Zhang et al., Neural Networks 2024) / P = avg of 4 edge deviations normalized by GT w/h

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"inner_piou"` | — |
| `loss_params.inner_ratio` | — | `0.8` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossInnerPIoU](../ultralytics/utils/loss_plugins/inner_piou_loss.py#L194) · 构造参数由父类继承。

#### YAML-135

**InnerPIoU2** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-InnerPIoU2.yaml)

- **设计与用途。** PIoU v2（聚焦机制增强的非单调版）+ Inner 0.8，piou_lambda=1.3（官方默认，消融 {1.1,1.3,1.5}）。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** + Inner-PIoU v2 bbox regression loss (innovation #3, non-monotonic focusing) / loss_name: inner_piou2 / Main term : Powerful-IoU v2 (Zhang et al., Neural Networks 2024) / x = exp(-P) * Lambda

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"inner_piou2"` | — |
| `loss_params.inner_ratio` | — | `0.8` | — |
| `loss_params.piou_lambda` | — | `1.3` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossInnerPIoU2](../ultralytics/utils/loss_plugins/inner_piou_loss.py#L199) · 构造参数由父类继承。

#### YAML-136

**InnerSIoU** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-InnerSIoU.yaml)

- **设计与用途。** SIoU（角度-距离-形状四项解耦惩罚）+ Inner 辅助框（inner_ratio=1.25 外扩口径，来自 UAV-DETR 的 Inner-SIoU 组合）。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** Inner-SIoU = SIoU (Scylla IoU) + Inner-IoU / Inner-IoU: Scale both predicted and GT boxes by a ratio (center-fixed) / before computing IoU. When ratio > 1 (UAV-DETR default: 1.25), the / "outer" boxes are larger, providing softer gradients for low-IoU
- **仓库注释中的文献线索。** SIoU (Scylla IoU, Zhora et al., arXiv 2205.12740):

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"inner_siou"` | — |
| `loss_params.inner_ratio` | — | `1.25` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossInnerSIoU](../ultralytics/utils/loss_plugins/inner_siou_loss.py#L186) · `RTDETRDetectionLossInnerSIoU(*args, inner_ratio=0.7, **kwargs)` · `_get_loss_bbox` 由本类实现。

#### YAML-137

**InterpIoU** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-InterpIoU.yaml)

- **设计与用途。** 插值 IoU（Liu & Watanabe, Neurocomputing 2026）：抛弃手工距离/形状惩罚，改用插值框 `InterpIoU = IoU(B,Bgt) + IoU(B_i,Bgt) − 1`，B_i=(1−alpha)B+alpha·Bgt；`dynamic_interp: true` → **D-InterpIoU**（逐样本 alpha=1−IoU，clamp 到 [lv=0.6, hv=0.99]，低 IoU 时插值框更靠近 GT 保梯度存活）；false → 静态 alpha=interp_coe 0.98。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** + Pure InterpIoU bbox regression loss (NO Inner-IoU term) / loss_name: interpiou / Pure InterpIoU / D-InterpIoU bbox regression loss / (Liu & Watanabe, "InterpIoU: Robust bounding box regression loss within an
- **仓库注释中的文献线索。** interpolation-based IoU framework", Neurocomputing 666 (2026) 132230; / official code: https://github.com/NuayHL/interpiou)

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"interpiou"` | — |
| `loss_params.dynamic_interp` | — | `true` | — |
| `loss_params.interp_coe` | — | `0.98` | — |
| `loss_params.lv` | — | `0.6` | — |
| `loss_params.hv` | — | `0.99` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossInterpIoU](../ultralytics/utils/loss_plugins/interpiou_loss.py#L123) · `RTDETRDetectionLossInterpIoU(*args, dynamic_interp=True, interp_coe=0.98, lv=0.6, hv=0.99, **kwargs)` · `_get_loss_bbox` 由本类实现。

#### YAML-138

**JitteringIoU-InnerIoU** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-JitteringIoU-InnerIoU.yaml)

- **设计与用途。** 抖动候选的 IoU 项换 Inner-IoU、保留中心距惩罚——抖动 × Inner 交叉组合。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** Replace each jittered DIoU candidate's IoU term with Inner-IoU; retain its center-distance penalty.

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"jittering_inner_iou"` | — |
| `loss_params.inner_ratio` | — | `0.9` | — |
| `loss_params.jitter_ratio` | — | `0.1` | — |
| `loss_params.jitter_metric` | — | `"diou"` | — |
| `loss_params.jitter_normalize` | — | `true` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossJitteringInnerIoU](../ultralytics/utils/loss_plugins/jittering_inner_iou_loss.py#L10) · `RTDETRDetectionLossJitteringInnerIoU(*args, inner_ratio=0.9, **kwargs)`

#### YAML-139

**JitteringIoU** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-JitteringIoU.yaml)

- **设计与用途。** Point Teacher GT 尺寸抖动：对 GT 做抖动产生多个候选再聚合（RT-DETR 预设用 DIoU 保分离框的中心梯度；jitter_metric: iou + jitter_normalize: false 可切非归一化口径）。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** Replace the matched-box GIoU loss with Point Teacher GT size jitter. / RT-DETR preset: DIoU retains center gradients for disjoint boxes. / For the unnormalized IoU form, set jitter_metric: iou and jitter_normalize: false.

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"jittering_iou"` | — |
| `loss_params.jitter_ratio` | — | `0.1` | — |
| `loss_params.jitter_metric` | — | `"diou"` | — |
| `loss_params.jitter_normalize` | — | `true` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossJitteringIoU](../ultralytics/utils/loss_plugins/jittering_iou_loss.py#L9) · `RTDETRDetectionLossJitteringIoU(*args, jitter_ratio=0.1, jitter_metric='diou', jitter_normalize=True, **kwargs)` · `_get_loss_bbox` 由本类实现。

#### YAML-140

**LateMarginalCoverage** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-LateMarginalCoverage.yaml)

- **设计与用途。** 晚期边际覆盖损失（训练晚期启动）：训有用的框边缘 + 提升编码器 proposal 覆盖率——按基线训练设置从头跑的新实验。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** FSV7 late marginal coverage loss. Start from a new run with the baseline training settings. / Native-only through epoch 120, full strength at epoch 215 and through the end. / In input pixels. Set individual gains to zero for causal ablations.

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"late_marginal_coverage"` | — |
| `loss_params.ramp_epochs` | — | `[120, 215]` | — |
| `loss_params.final_edge_gain` | — | `1.0` | — |
| `loss_params.encoder_edge_gain` | — | `0.5` | — |
| `loss_params.reserve_gain` | — | `0.65` | — |
| `loss_params.edge_step_px` | — | `0.5` | — |
| `loss_params.reserve_size` | — | `512` | — |
| `loss_params.max_promotions` | — | `12` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossLateMarginalCoverage](../ultralytics/utils/loss_plugins/late_marginal_coverage_loss.py#L14) · `RTDETRDetectionLossLateMarginalCoverage(*args, ramp_epochs=(120, 215), final_edge_gain=1.0, encoder_edge_gain=0.5, reserve_gain=0.65, edge_step_px=0.5, reserve_size=512, max_promotions=12, **kwargs)` · `forward` 由本类实现。

#### YAML-142

**MalInterpIoU** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-MalInterpIoU.yaml)

- **设计与用途。** DEIM MAL 分类 + D-InterpIoU 回归 + 可匹配度耦合：VFL 换成 MALoss（负样本权重 sigmoid(pred)^gamma）；可选插值精修耦合（couple_target=true, couple_beta=0.5, mal_gamma=2.0）——本系唯一同时改分类与回归的插件，也是 mal_alpha=null（DEIM 默认关）的保底口径。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** + Mal-InterpIoU loss (innovation #3, coupled variant) / loss_name: mal_interpiou / positives weight=1; negatives weight=sigmoid(pred)^gamma; / soft targets = localization quality^gamma
- **仓库注释中的文献线索。** Classification : MALoss (DEIM, CVPR 2025) — replaces VFL / Regression : Dynamic InterpIoU (Liu & Watanabe, Neurocomputing 2026)

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"mal_interpiou"` | — |
| `loss_params.mal_gamma` | — | `2.0` | — |
| `loss_params.mal_alpha` | — | `null` | — |
| `loss_params.couple_target` | — | `true` | — |
| `loss_params.couple_beta` | — | `0.5` | — |
| `loss_params.dynamic_interp` | — | `true` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossMalInterpIoU](../ultralytics/utils/loss_plugins/mal_interpiou_loss.py#L99) · `RTDETRDetectionLossMalInterpIoU(*args, mal_gamma=2.0, mal_alpha=None, couple_target=True, couple_beta=0.5, dynamic_interp=True, interp_alpha=0.99, **kwargs)` · `_get_loss_bbox`, `_get_loss` 由本类实现。

#### YAML-143

**MalShape** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-MalShape.yaml)

- **设计与用途。** MALoss 分类 + Shape-IoU 回归组合（ED-DETR 移植）：MAL 负样本 sigmoid^gamma 重加权 × Shape-IoU 各向异性几何（shape_scale 0.1, mal_gamma 1.5），分类与回归双通道正交改进的一次性组合探针。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** Mal-Shape Loss = MALoss (classification) + Shape-IoU (regression) / - Replaces VFL/Focal classification loss with Matching-Aware Loss. / - gt_scores are raised to power gamma before computing VFL. / - VFL output is weighted by sigmoid(pred)^gamma for negatives,
- **仓库注释中的文献线索。** MALoss (CVPR 2025 DEIM): / Regression", https://github.com/malaghoureuse/DCIDETR):

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"mal_shape"` | — |
| `loss_params.shape_scale` | — | `0.1` | — |
| `loss_params.mal_gamma` | — | `1.5` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossMalShape](../ultralytics/utils/loss_plugins/mal_shape_loss.py#L132) · `RTDETRDetectionLossMalShape(*args, shape_scale=0.0, mal_gamma=1.5, mal_alpha=None, **kwargs)` · `_get_loss_bbox`, `_get_loss` 由本类实现。

#### YAML-144

**MGIoU-HBB-InnerIoU** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-MGIoU-HBB-InnerIoU.yaml)

- **设计与用途。** MGIoU 的 x/y 投影 IoU 项换 1-D Inner-IoU，保留原 gap 惩罚——度量内嵌辅助框消融。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** Replace the x/y projected IoU terms with 1-D Inner-IoU; retain the original gap penalties.

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"mgiou_hbb_inner_iou"` | — |
| `loss_params.inner_ratio` | — | `0.9` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossMGIoUHBBInnerIoU](../ultralytics/utils/loss_plugins/mgiou_hbb_inner_iou_loss.py#L8) · `RTDETRDetectionLossMGIoUHBBInnerIoU(*args, inner_ratio=0.9, **kwargs)`

#### YAML-145

**MGIoU-HBB-IoUScale** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-MGIoU-HBB-IoUScale.yaml)

- **设计与用途。** MGIoU-HBB + IoU 自适应爬升（1×→4×），与 GCD-IoUScale 同思路的 MGIoU 版。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** Per matched box: 1x at low IoU, linear ramp to 4x for refinement.

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"mgiou_hbb_iou_scale"` | — |
| `loss_params.iou_low` | — | `0.55` | — |
| `loss_params.iou_high` | — | `0.8` | — |
| `loss_params.max_scale` | — | `4.0` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossMGIoUHBBIoUScale](../ultralytics/utils/loss_plugins/mgiou_hbb_iou_scale_loss.py#L10) · `RTDETRDetectionLossMGIoUHBBIoUScale(*args, iou_low=0.55, iou_high=0.8, max_scale=4.0, **kwargs)`

#### YAML-146

**MGIoU-HBB-X2** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-MGIoU-HBB-X2.yaml)

- **设计与用途。** MGIoU-HBB 整体 ×2 / ×4 权重网格（×4 为激进精修端）。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **仓库注释中的文献线索。** Replace the matched-box GIoU loss with AAAI 2026 MGIoU-HBB.

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"mgiou_hbb_x2"` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossMGIoUHBBX2](../ultralytics/utils/loss_plugins/mgiou_hbb_x2_loss.py#L4) · 构造参数由父类继承。

#### YAML-147

**MGIoU-HBB-X4** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-MGIoU-HBB-X4.yaml)

- **设计与用途。** Quadruple the original MGIoU-HBB geometry loss.
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **仓库注释中的文献线索。** Replace the matched-box GIoU loss with AAAI 2026 MGIoU-HBB.

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"mgiou_hbb_x4"` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossMGIoUHBBX4](../ultralytics/utils/loss_plugins/mgiou_hbb_x4_loss.py#L4) · 构造参数由父类继承。

#### YAML-148

**MGIoU-HBB** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-MGIoU-HBB.yaml)

- **设计与用途。** MGIoU-HBB（AAAI 2026）：水平框形态的 MGIoU 度量替换 GIoU。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **仓库注释中的文献线索。** Replace the matched-box GIoU loss with AAAI 2026 MGIoU-HBB.

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"mgiou_hbb"` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossMGIoUHBB](../ultralytics/utils/loss_plugins/mgiou_hbb_loss.py#L9) · 构造参数由父类继承。 · `_get_loss_bbox` 由本类实现。

#### YAML-149

**NeighborOverlap** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-NeighborOverlap.yaml)

- **设计与用途。** 匹配邻居重叠损失（Point2RBox-v2, CVPR 2025）：惩罚匹配框与其近邻预测的重叠——密集场景"预测成对塌向同一 GT"的去重正则，标准 AIFI 版。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **仓库注释中的文献线索。** Standard-AIFI FSV7 + matched neighbor overlap loss (Point2RBox-v2, CVPR 2025).

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"neighbor_overlap"` | — |
| `loss_params.max_weight` | — | `0.05` | — |
| `loss_params.margin` | — | `0.05` | — |
| `loss_params.smooth_beta` | — | `0.05` | — |
| `loss_params.start_epoch` | — | `0` | — |
| `loss_params.full_epoch` | — | `1` | — |
| `loss_params.min_iou` | — | `0.5` | — |
| `loss_params.small_px` | — | `32.0` | — |
| `loss_params.max_distance` | — | `2.5` | — |
| `loss_params.ambiguous_iou` | — | `0.8` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossNeighborOverlap](../ultralytics/utils/loss_plugins/neighbor_overlap_loss.py#L20) · `RTDETRDetectionLossNeighborOverlap(*args, max_weight=0.05, margin=0.05, smooth_beta=0.05, start_epoch=0, full_epoch=1, min_iou=0.5, small_px=32.0, max_distance=2.5, ambiguous_iou=0.8, **kwargs)` · `forward`, `_get_loss` 由本类实现。

#### YAML-152

**PEQVFL** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-PEQVFL.yaml)

- **设计与用途。** 扰动期望质量目标（UGS, ICCV 2025 不确定性思想）：质量目标 q 改为扰动期望形式，让 VFL 目标对框抖动鲁棒。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"peq_vfl"` | — |
| `loss_params.beta` | — | `0.25` | — |
| `loss_params.shift_px` | — | `0.5` | — |
| `loss_params.max_shift_ratio` | — | `0.1` | — |
| `loss_params.ramp_fraction` | — | `0.2` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossPEQVFL](../ultralytics/utils/loss_plugins/peq_vfl_loss.py#L9) · `RTDETRDetectionLossPEQVFL(*args, beta=0.25, shift_px=0.5, max_shift_ratio=0.1, ramp_fraction=0.2, **kwargs)` · `forward`, `_get_loss` 由本类实现。

#### YAML-154

**QuerySupplement** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-QuerySupplement.yaml)

- **设计与用途。** 覆盖率排序监督（编码器原生 score head 上）：RTDETRDecoderQuerySupplement token + coverage 排序损失，双通道注入。
- **改动范围。** 模型头或融合、顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** Coverage-ranked supervision on the native encoder score head.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderQuerySupplement", ["nc", 256, 300, 4, 8, 3, {"start_epoch": 31, "pool_size": 300, "max_swaps": 3, "rank_weight": 0.04, "decode_weight": 0.0}]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-QuerySupplement.yaml#L72) |

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"query_supplement"` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossQuerySupplement](../ultralytics/utils/loss_plugins/query_supplement_loss.py#L281) · 构造参数由父类继承。 · `forward` 由本类实现。
- [RTDETRDecoderQuerySupplement](../ultralytics/utils/loss_plugins/query_supplement_loss.py#L193) · `RTDETRDecoderQuerySupplement(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, params=None)` · `forward`, `_get_decoder_input` 由本类实现。

#### YAML-155

**QuerySupplementDecode** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-QuerySupplementDecode.yaml)

- **设计与用途。** 上一行 + 同一批 proposal 的 GT 解码监督（decode 版）。
- **改动范围。** 模型头或融合、顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** Coverage-ranked supervision plus GT decoding of the same proposals.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderQuerySupplement", ["nc", 256, 300, 4, 8, 3, {"start_epoch": 31, "pool_size": 300, "max_swaps": 3, "rank_weight": 0.04, "decode_weight": 0.3}]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-QuerySupplementDecode.yaml#L72) |

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"query_supplement_decode"` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossQuerySupplementDecode](../ultralytics/utils/loss_plugins/query_supplement_decode_loss.py#L74) · 构造参数由父类继承。
- [RTDETRDecoderQuerySupplement](../ultralytics/utils/loss_plugins/query_supplement_loss.py#L193) · `RTDETRDecoderQuerySupplement(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, params=None)` · `forward`, `_get_decoder_input` 由本类实现。

#### YAML-156

**SDLoss** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SDLoss.yaml)

- **设计与用途。** SD Loss（SDB 版）忠实移植（AAAI 2025, Yang et al. 红外小目标）：GT 像素面积 <81px²（<9x9）时动态系数 beta=min(gt_area·delta/81, delta) <delta——侧重中心距离项、抑制长宽比形状项（微小目标先要中心准）；面积 ≥81px² 时 beta=delta，精确退化为标准 CIoU（正常/大目标精度无损）；仅替换 GIoU 项，sd_delta=0.5。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** Dynamic Loss for Infrared Small Target Detection", 39(9):9202-9210): / - Replaces the GIoU regression term with SDIoU (SDB version of SD Loss). / - SDIoU dynamically trades off the location term (center distance) and the / beta = min(gt_area_px * sd_delta / 81, sd_delta)
- **仓库注释中的文献线索。** Loss change (AAAI 2025, Yang et al., "Pinwheel-Shaped Convolution and Scale-Based / scale/shape term (aspect-ratio consistency) based on GT pixel area:

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"sd"` | — |
| `loss_params.sd_delta` | — | `0.5` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossSD](../ultralytics/utils/loss_plugins/sd_loss.py#L148) · `RTDETRDetectionLossSD(*args, sd_delta=0.5, sd_img_size=None, **kwargs)` · `forward`, `_get_loss_bbox` 由本类实现。

#### YAML-158

**ShapeIoU** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-ShapeIoU.yaml)

- **设计与用途。** Shape-IoU（DCIDETR 移植）：由 GT 宽高比导出各向异性权重 (ww,hh) 缩放距离/形状惩罚项——横向长目标放大 y 向误差、纵向长目标放大 x 向误差，使几何约束贴合目标形状；shape_scale=0.1 为形状权重指数。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** Loss change (Zhang et al., "Shape-IoU: Shape-Aware IoU for Bounding Box / - Replaces the GIoU regression term with Shape-IoU. / - Shape-IoU introduces anisotropic weights (ww, hh) derived from the GT / box aspect ratio, so that the distance and shape penalty terms are
- **仓库注释中的文献线索。** Regression", https://github.com/malaghoureuse/DCIDETR):

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"shape_iou"` | — |
| `loss_params.shape_scale` | — | `0.1` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossShapeIoU](../ultralytics/utils/loss_plugins/shape_iou_loss.py#L120) · `RTDETRDetectionLossShapeIoU(*args, shape_scale=0.0, **kwargs)` · `_get_loss_bbox` 由本类实现。

#### YAML-159

**SQA** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SQA.yaml)

- **设计与用途。** 分阶段质量对齐（从头训）：只动常规编码器/末层损失，cls_gain=0, reg_mix=0 严格退化基线；ramp 1–10 epoch 原始、11–40 线性爬升、40+ 全量。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** SQA: train from scratch with the original train.py. / Same architecture and original matcher. Only regular encoder/final losses change. / cls_gain=0 and reg_mix=0 restore the original loss exactly. / start_epoch counts completed epochs: 1-10 original, 11-40 ramp, 40+ full.

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"sqa"` | — |
| `loss_params.cls_gain` | — | `0.5` | — |
| `loss_params.reg_mix` | — | `0.35` | — |
| `loss_params.enc_gain` | — | `0.5` | — |
| `loss_params.quality_min` | — | `0.3` | — |
| `loss_params.size_max_px` | — | `32.0` | — |
| `loss_params.short_max_px` | — | `16.0` | — |
| `loss_params.side_floor_px` | — | `8.0` | — |
| `loss_params.relative_scale` | — | `2.0` | — |
| `loss_params.huber_beta` | — | `0.1` | — |
| `loss_params.start_epoch` | — | `10` | — |
| `loss_params.full_epoch` | — | `40` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossSQA](../ultralytics/utils/loss_plugins/sqa_loss.py#L20) · `RTDETRDetectionLossSQA(*args, cls_gain=0.5, reg_mix=0.35, enc_gain=0.5, quality_min=0.3, size_max_px=32.0, short_max_px=16.0, side_floor_px=8.0, relative_scale=2.0, huber_beta=0.1, start_epoch=10, full_epoch=40, **kwargs)` · `forward`, `_get_loss` 由本类实现。

#### YAML-160

**SQAv2** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SQAv2.yaml)

- **设计与用途。** SQA 权重的短微调版：ramp 从微调首 epoch 起步、3 epoch 到全量。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** FSV7 architecture with SQAv2 for short fine-tuning from SQA weights. / The shared loss ramp starts at the first fine-tuning epoch and is full at epoch 3. / P5 -> Y5 / FPN: Y5 and P4 -> Y4

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"sqa_v2"` | — |
| `loss_params.cls_gain` | — | `0.0` | — |
| `loss_params.reg_mix` | — | `0.35` | — |
| `loss_params.enc_gain` | — | `0.5` | — |
| `loss_params.size_max_px` | — | `32.0` | — |
| `loss_params.short_max_px` | — | `16.0` | — |
| `loss_params.side_floor_px` | — | `8.0` | — |
| `loss_params.relative_scale` | — | `2.0` | — |
| `loss_params.huber_beta` | — | `0.1` | — |
| `loss_params.rank_gain` | — | `0.1` | — |
| `loss_params.rank_pos_iou` | — | `0.5` | — |
| `loss_params.rank_neg_iou` | — | `0.4` | — |
| `loss_params.start_epoch` | — | `0` | — |
| `loss_params.full_epoch` | — | `3` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossSQAv2](../ultralytics/utils/loss_plugins/sqa_v2_loss.py#L14) · `RTDETRDetectionLossSQAv2(*args, cls_gain=0.0, rank_gain=0.1, rank_pos_iou=0.5, rank_neg_iou=0.4, **kwargs)` · `forward`, `_get_loss` 由本类实现。

#### YAML-162

**SRMAL-g1p0** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SRMAL-g1p0.yaml)

- **设计与用途。** MAL 目标指数扫描（1.0≈VFL 式一次方目标；2.5 更强排序判别）
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7 + SRMAL-g1p0 / === SR-MAL: gamma敏感性: 1.0(一次方目标, VFL式) ===
- **源码中的文献线索。** 在 MAL 框架 (DEIM, CVPR 2025) 下计算: / 灵感来源(均已核实正式发表): / DEIM: DETR with Improved Matching for Fast Convergence, CVPR 2025 (MAL) / ICCV 2025 (微小框几何度量高噪声的动机)

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"sr_mal"` | — |
| `loss_params.gamma` | — | `1.0` | — |
| `loss_params.tau` | — | `0.03125` | — |
| `loss_params.nwd_const` | — | `0.02` | — |
| `loss_params.align_matcher` | — | `true` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossSRMAL](../ultralytics/utils/loss_plugins/sr_mal_loss.py#L112) · `RTDETRDetectionLossSRMAL(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, gamma=2.0, tau=0.03125, nwd_const=0.02, align_matcher=True, **kw)` · `_get_loss`, `_get_loss_class` 由本类实现。

#### YAML-163

**SRMAL-g1p5** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SRMAL-g1p5.yaml)

- **设计与用途。** SR-MAL: 尺度鲁棒匹配性监督 (组件A质量目标 + 组件B匹配对齐)。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7 + SRMAL-g1p5 / === SR-MAL: gamma敏感性: 1.5 ===
- **源码中的文献线索。** 在 MAL 框架 (DEIM, CVPR 2025) 下计算: / 灵感来源(均已核实正式发表): / DEIM: DETR with Improved Matching for Fast Convergence, CVPR 2025 (MAL) / ICCV 2025 (微小框几何度量高噪声的动机)

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"sr_mal"` | — |
| `loss_params.gamma` | — | `1.5` | — |
| `loss_params.tau` | — | `0.03125` | — |
| `loss_params.nwd_const` | — | `0.02` | — |
| `loss_params.align_matcher` | — | `true` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossSRMAL](../ultralytics/utils/loss_plugins/sr_mal_loss.py#L112) · `RTDETRDetectionLossSRMAL(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, gamma=2.0, tau=0.03125, nwd_const=0.02, align_matcher=True, **kw)` · `_get_loss`, `_get_loss_class` 由本类实现。

#### YAML-164

**SRMAL-g2p5** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SRMAL-g2p5.yaml)

- **设计与用途。** SR-MAL: 尺度鲁棒匹配性监督 (组件A质量目标 + 组件B匹配对齐)。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7 + SRMAL-g2p5 / === SR-MAL: gamma敏感性: 2.5(更强排序判别) ===
- **源码中的文献线索。** 在 MAL 框架 (DEIM, CVPR 2025) 下计算: / 灵感来源(均已核实正式发表): / DEIM: DETR with Improved Matching for Fast Convergence, CVPR 2025 (MAL) / ICCV 2025 (微小框几何度量高噪声的动机)

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"sr_mal"` | — |
| `loss_params.gamma` | — | `2.5` | — |
| `loss_params.tau` | — | `0.03125` | — |
| `loss_params.nwd_const` | — | `0.02` | — |
| `loss_params.align_matcher` | — | `true` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossSRMAL](../ultralytics/utils/loss_plugins/sr_mal_loss.py#L112) · `RTDETRDetectionLossSRMAL(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, gamma=2.0, tau=0.03125, nwd_const=0.02, align_matcher=True, **kw)` · `_get_loss`, `_get_loss_class` 由本类实现。

#### YAML-165

**SRMAL-noAlign** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SRMAL-noAlign.yaml)

- **设计与用途。** 关组件 B（隔离"分配-监督对齐"贡献）
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7 + SRMAL-noAlign / === SR-MAL: 组件B消融: 关闭匹配对齐(仅组件A) ===
- **源码中的文献线索。** 在 MAL 框架 (DEIM, CVPR 2025) 下计算: / 灵感来源(均已核实正式发表): / DEIM: DETR with Improved Matching for Fast Convergence, CVPR 2025 (MAL) / ICCV 2025 (微小框几何度量高噪声的动机)

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"sr_mal"` | — |
| `loss_params.gamma` | — | `2.0` | — |
| `loss_params.tau` | — | `0.03125` | — |
| `loss_params.nwd_const` | — | `0.02` | — |
| `loss_params.align_matcher` | — | `false` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossSRMAL](../ultralytics/utils/loss_plugins/sr_mal_loss.py#L112) · `RTDETRDetectionLossSRMAL(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, gamma=2.0, tau=0.03125, nwd_const=0.02, align_matcher=True, **kw)` · `_get_loss`, `_get_loss_class` 由本类实现。

#### YAML-166

**SRMAL-pureMAL** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SRMAL-pureMAL.yaml)

- **设计与用途。** lam 恒 0 ⇒ 精确退化为原味 DEIM MAL（纯探针）
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7 + SRMAL-pureMAL / === SR-MAL: 纯DEIM MAL探针: tau=0 => lam恒0, 纯IoU质量+MAL加权 ===
- **源码中的文献线索。** 在 MAL 框架 (DEIM, CVPR 2025) 下计算: / 灵感来源(均已核实正式发表): / DEIM: DETR with Improved Matching for Fast Convergence, CVPR 2025 (MAL) / ICCV 2025 (微小框几何度量高噪声的动机)

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"sr_mal"` | — |
| `loss_params.gamma` | — | `2.0` | — |
| `loss_params.tau` | — | `0.0` | — |
| `loss_params.nwd_const` | — | `0.02` | — |
| `loss_params.align_matcher` | — | `true` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossSRMAL](../ultralytics/utils/loss_plugins/sr_mal_loss.py#L112) · `RTDETRDetectionLossSRMAL(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, gamma=2.0, tau=0.03125, nwd_const=0.02, align_matcher=True, **kw)` · `_get_loss`, `_get_loss_class` 由本类实现。

#### YAML-167

**SRMAL-t16** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SRMAL-t16.yaml)

- **设计与用途。** 尺度分界扫描（更多/更少目标被划入 NWD 托举区）
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7 + SRMAL-t16 / === SR-MAL: tau敏感性: 1/16=0.0625(混合扩展到中尺度) ===
- **源码中的文献线索。** 在 MAL 框架 (DEIM, CVPR 2025) 下计算: / 灵感来源(均已核实正式发表): / DEIM: DETR with Improved Matching for Fast Convergence, CVPR 2025 (MAL) / ICCV 2025 (微小框几何度量高噪声的动机)

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"sr_mal"` | — |
| `loss_params.gamma` | — | `2.0` | — |
| `loss_params.tau` | — | `0.0625` | — |
| `loss_params.nwd_const` | — | `0.02` | — |
| `loss_params.align_matcher` | — | `true` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossSRMAL](../ultralytics/utils/loss_plugins/sr_mal_loss.py#L112) · `RTDETRDetectionLossSRMAL(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, gamma=2.0, tau=0.03125, nwd_const=0.02, align_matcher=True, **kw)` · `_get_loss`, `_get_loss_class` 由本类实现。

#### YAML-168

**SRMAL-t64** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SRMAL-t64.yaml)

- **设计与用途。** SR-MAL: 尺度鲁棒匹配性监督 (组件A质量目标 + 组件B匹配对齐)。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7 + SRMAL-t64 / === SR-MAL: tau敏感性: 1/64=0.015625(激进小目标专属) ===
- **源码中的文献线索。** 在 MAL 框架 (DEIM, CVPR 2025) 下计算: / 灵感来源(均已核实正式发表): / DEIM: DETR with Improved Matching for Fast Convergence, CVPR 2025 (MAL) / ICCV 2025 (微小框几何度量高噪声的动机)

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"sr_mal"` | — |
| `loss_params.gamma` | — | `2.0` | — |
| `loss_params.tau` | — | `0.015625` | — |
| `loss_params.nwd_const` | — | `0.02` | — |
| `loss_params.align_matcher` | — | `true` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossSRMAL](../ultralytics/utils/loss_plugins/sr_mal_loss.py#L112) · `RTDETRDetectionLossSRMAL(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, gamma=2.0, tau=0.03125, nwd_const=0.02, align_matcher=True, **kw)` · `_get_loss`, `_get_loss_class` 由本类实现。

#### YAML-169

**SRMAL** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SRMAL.yaml)

- **设计与用途。** 完整版（DEIM 默认 gamma + 32px 分界 + 对齐）
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7 + SRMAL / === SR-MAL: gamma 2.0(DEIM默认), tau 1/32, 组件A+B完整 ===
- **源码中的文献线索。** 在 MAL 框架 (DEIM, CVPR 2025) 下计算: / 灵感来源(均已核实正式发表): / DEIM: DETR with Improved Matching for Fast Convergence, CVPR 2025 (MAL) / ICCV 2025 (微小框几何度量高噪声的动机)

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"sr_mal"` | — |
| `loss_params.gamma` | — | `2.0` | — |
| `loss_params.tau` | — | `0.03125` | — |
| `loss_params.nwd_const` | — | `0.02` | — |
| `loss_params.align_matcher` | — | `true` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossSRMAL](../ultralytics/utils/loss_plugins/sr_mal_loss.py#L112) · `RTDETRDetectionLossSRMAL(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, gamma=2.0, tau=0.03125, nwd_const=0.02, align_matcher=True, **kw)` · `_get_loss`, `_get_loss_class` 由本类实现。

#### YAML-170

**SUAL-B** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SUAL-B.yaml)

- **设计与用途。** UR 单因子探针（Probe B）：只保留 (1−GIoU)·(1+rho·u_hat) 不确定性重加权；修复 SUAL 的 per-batch max 归一化噪声——u_hat 改为 (std/u_ref).clamp(0,1)，u_ref 为跨层 std 运行均值的 detached EMA（u_ref_init=0.02, momentum=0.99）。用于隔离 UR 组件是否为 SUAL 训练失败源。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** Architecture: IDENTICAL to rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml (V7). / Only the localization loss is replaced, selected through loss_name / / loss_params and resolved by RTDETRDetectionModel.init_criterion() -> / ultralytics/utils/loss_plugins -> RTDETRDetectionLossSUALUR.

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"sual_ur"` | — |
| `loss_params.sual_rho` | — | `1.0` | — |
| `loss_params.u_ref_init` | — | `0.02` | — |
| `loss_params.u_ref_momentum` | — | `0.99` | — |
| `loss_params.u_log_every` | — | `200` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossSUALUR](../ultralytics/utils/loss_plugins/sual_ur_loss.py#L57) · `RTDETRDetectionLossSUALUR(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=True, use_sl=False, use_emasl=False, use_svfl=False, use_emasvfl=False, use_mal=False, sual_rho=1.0, u_ref_init=0.02, u_ref_momentum=0.99, u_log_every=200, **kwargs)` · `_get_loss_bbox`, `forward` 由本类实现。

#### YAML-171

**SUAL** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SUAL.yaml)

- **设计与用途。** **尺度×不确定性感知定位**（详见 mydocs《SUAL_Loss_说明》）：Scale 分支忠实移植 SLS（CVPR 2024, MSHNet）——面积差加权 `alpha=(min(A_p,A_gt)+dis)/(max(A_p,A_gt)+dis)` 作用于 `1−alpha·IoU`，加极坐标中心位置惩罚（角度项+径向比）替换 L1，梯度经 A_p 回流主动缩小尺度差；Uncertainty 分支为 UGS（ICCV 2025）的**零参数思想适配**——SQCL 软量化分类式定位 CE（坐标→gamma 幂映射 bin→核 softmax→CE，梯度有界且远离目标时饱和）、UM 跨 decoder 层匹配框方差最小化（面积反比加权，小目标优先稳定）、rho 不确定性 IoU 重加权 `w_u=1+rho·û`（û 为跨层 std 批内归一化）。cls/匹配/DN 全不变。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** Architecture: IDENTICAL to rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml (V7). / Only the localization loss is replaced, selected through loss_name / / loss_params and resolved by RTDETRDetectionModel.init_criterion() -> / ultralytics/utils/loss_plugins -> RTDETRDetectionLossSUAL.
- **仓库注释中的文献线索。** [1] Scale branch (SLS, CVPR 2024, Liu et al.): / [2] Uncertainty branch (UGS-inspired, ICCV 2025, parameter-free): / --- [2] UGS-inspired uncertainty branch ---

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"sual"` | — |
| `loss_params.sls_iou` | — | `"giou"` | — |
| `loss_params.sls_loc_weight` | — | `1.0` | — |
| `loss_params.sqcl_bins` | — | `32` | — |
| `loss_params.sqcl_sigma` | — | `1.0` | — |
| `loss_params.sqcl_nonuniform` | — | `1.0` | — |
| `loss_params.sqcl_weight` | — | `1.0` | — |
| `loss_params.um_weight` | — | `0.5` | — |
| `loss_params.um_area_ref` | — | `0.01` | — |
| `loss_params.um_gamma` | — | `0.5` | — |
| `loss_params.um_w_max` | — | `4.0` | — |
| `loss_params.sual_rho` | — | `1.0` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossSUAL](../ultralytics/utils/loss_plugins/sual_loss.py#L68) · `RTDETRDetectionLossSUAL(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=True, use_sl=False, use_emasl=False, use_svfl=False, use_emasvfl=False, use_mal=False, sls_iou='giou', sls_loc_weight=1.0, sqcl_bins=32, sqcl_sigma=1.0, sqcl_nonuniform=1.0, sqcl_weight=1.0, um_weight=0.5, um_area_ref=0.01, um_gamma=0.5, um_w_max=4.0, sual_rho=1.0)` · `_get_loss_bbox`, `forward` 由本类实现。

#### YAML-172

**ThermalInnerIoU** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-ThermalInnerIoU.yaml)

- **设计与用途。** ThermalIoU（IEEE SPL 2026）+ Inner 0.8：L=(1−ThermalIoU)+IoU_hard−IoU_inner；ThermalIoU 以热扩散模型（尺度因子 lambda_scale=0.3、最小扩散半径 sigma_min=0.01、60×60 loss 网格、可选 E_anneal 退火=0 关）软化 IoU 度量。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** ---- innovation #3: bbox regression loss ------------------------------------
- **源码中的文献线索。** Inner-IoU: Zhang et al., arXiv 2311.02877

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"thermal_inner_iou"` | — |
| `loss_params.inner_ratio` | — | `0.8` | — |
| `loss_params.lambda_scale` | — | `0.3` | — |
| `loss_params.sigma_min` | — | `0.01` | — |
| `loss_params.E_anneal` | — | `0` | — |
| `loss_params.grid_size` | — | `60` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossThermalInnerIoU](../ultralytics/utils/loss_plugins/thermal_inner_iou_loss.py#L128) · `RTDETRDetectionLossThermalInnerIoU(*args, inner_ratio=0.8, lambda_scale=0.3, sigma_min=0.01, E_anneal=0, grid_size=60, **kwargs)` · `_get_loss_bbox` 由本类实现。

#### YAML-173

**TSL** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-TSL.yaml)

- **设计与用途。** **Tri-Scale 三正交组件**（详见 mydocs《TriScale_Loss_说明》）：[1] SD 回归侧——面积自适应 L1 调度（小目标 x/y 权重↑、大目标 w/h 权重↑，sd_strength=0.5 软化）+ GIoU 面积增益 `g=clamp((a_ref/a)^0.5, 1, 2.0)`（v1.1 修订：上限从 4.0 降到 2.0，防早期 giou 梯度膨胀 ~3.7x；8000 iter warmup）；[2] PGDE 监督密度侧——无参数多尺度高斯分布图（σ=0.25·max(w,h)）在 64/32/16 三栅格与预测分布做 soft-Dice 对齐，把稀疏 query 监督变稠密空间监督；[3] SARD 监督质量侧——结构重要性加权（边界显著性+几何复杂度+局部结构变化，权重 [0.3,1]）的跨 decoder 层自蒸馏（teacher=最后一层 detach，T=2）。三开关可独立消融（use_sd/use_pgde/use_sard）。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** Architecture: IDENTICAL to rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml (V7). / The only difference is the loss, selected through loss_name / loss_params / and resolved by RTDETRDetectionModel.init_criterion() -> / ultralytics/utils/loss_plugins.py -> TriScaleDetectionLoss.
- **仓库注释中的文献线索。** (idea: AAAI 2025, Scale-based Dynamic Loss) / (idea: CVPR 2025, PGDE) / (idea: CVPR 2026, SARD)

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"tri_scale"` | — |
| `loss_params.use_sd` | — | `true` | — |
| `loss_params.use_pgde` | — | `true` | — |
| `loss_params.use_sard` | — | `true` | — |
| `loss_params.sd_strength` | — | `0.5` | — |
| `loss_params.sd_a_min` | — | `1e-05` | — |
| `loss_params.sd_a_max` | — | `0.05` | — |
| `loss_params.sd_area_ref` | — | `0.01` | — |
| `loss_params.sd_giou_gamma` | — | `0.5` | — |
| `loss_params.sd_giou_max` | — | `2.0` | — |
| `loss_params.pgde_grids` | — | `[64, 32, 16]` | — |
| `loss_params.pgde_sigma_scale` | — | `0.25` | — |
| `loss_params.pgde_sigma_cells` | — | `2.5` | — |
| `loss_params.pgde_weight` | — | `2.0` | — |
| `loss_params.distill_weight` | — | `0.5` | — |
| `loss_params.distill_class` | — | `false` | — |
| `loss_params.distill_target` | — | `"max_teacher_gt"` | — |
| `loss_params.sard_T` | — | `2.0` | — |
| `loss_params.sard_ar_range` | — | `4.0` | — |
| `loss_params.sard_alpha` | — | `1.0` | — |
| `loss_params.sard_beta` | — | `1.0` | — |
| `loss_params.sard_gamma` | — | `1.0` | — |
| `loss_params.sard_imp_min` | — | `0.3` | — |
| `loss_params.aux_warmup_iters` | — | `8000` | — |

**实现入口与构造签名**

- [TriScaleDetectionLoss](../ultralytics/utils/loss_plugins/tri_scale_loss.py#L50) · `TriScaleDetectionLoss(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=True, use_sl=False, use_emasl=False, use_svfl=False, use_emasvfl=False, use_mal=False, use_sd=True, use_pgde=True, use_sard=True, sd_strength=1.0, sd_a_min=1e-05, sd_a_max=0.05, sd_area_ref=0.01, sd_giou_gamma=0.5, sd_giou_max=4.0, pgde_grids=(64, 32, 16), pgde_sigma_scale=0.25, pgde_sigma_cells=2.5, pgde_weight=2.0, distill_weight=0.5, distill_class=False, distill_target='max_teacher_gt', sard_T=2.0, sard_ar_range=4.0, sard_alpha=1.0, sard_beta=1.0, sard_gamma=1.0, sard_imp_min=0.3, aux_warmup_iters=8000)` · `_get_loss_bbox`, `forward` 由本类实现。

#### YAML-174

**VBGK** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-VBGK.yaml)

- **设计与用途。** 四论文组件集成（AAAI 2026 VBL + NeurIPS 2025 GCA + ICML 2025 Kendall-tau Rank + CVPR Findings VarGrad）：纯损失第三创新点，所有增益/边际清零时逐位退化为原生 RTDETRDetectionLoss（安全阀设计）。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** Pure loss-only third innovation on rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7 (backbone, AIFI, FPN/PAN, decoder unchanged). / Degenerates bit-exact to native RTDETRDetectionLoss when all gains/margins are zeroed. / 3. ICML 2025 Differentiable Kendall's tau Cross-Image Quality-Logit Ranking / 4. High-IoU GIoU preservation + strictly low-IoU center assist + VarGrad calibration
- **仓库注释中的文献线索。** FSV7 with VBGK (AAAI 2026 VBL + NeurIPS 2025 GCA + ICML 2025 Kendall-tau Rank + CVPR Findings VarGrad) / 1. AAAI 2026 Variation-Bounded BCE (curbs late-epoch val/cls_loss overfitting under constant LR) / 2. NeurIPS 2025 Generalized Class-Aware Confidence Margin (VisDrone train GT counts)

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"vbgk"` | — |
| `loss_params.vbl_a_start` | — | `0.0` | — |
| `loss_params.vbl_a_max` | — | `0.05` | — |
| `loss_params.vbl_start_epoch` | — | `40` | — |
| `loss_params.vbl_full_epoch` | — | `180` | — |
| `loss_params.gca_margin` | — | `0.35` | — |
| `loss_params.gca_pow` | — | `0.2` | — |
| `loss_params.gca_start_epoch` | — | `5` | — |
| `loss_params.gca_full_epoch` | — | `25` | — |
| `loss_params.class_counts` | — | `[79335, 27059, 10480, 144865, 24956, 12875, 4812, 3246, 5926, 29646]` | — |
| `loss_params.rank_gain` | — | `0.4` | — |
| `loss_params.rank_kappa` | — | `2.5` | — |
| `loss_params.rank_delta_iou` | — | `0.08` | — |
| `loss_params.rank_margin_scale` | — | `0.3` | — |
| `loss_params.rank_pos_min_iou` | — | `0.5` | — |
| `loss_params.rank_fp_max_iou` | — | `0.35` | — |
| `loss_params.rank_fp_min_score` | — | `0.15` | — |
| `loss_params.rank_max_fps_per_class` | — | `32` | — |
| `loss_params.rank_start_epoch` | — | `8` | — |
| `loss_params.rank_full_epoch` | — | `30` | — |
| `loss_params.low_iou_center_gain` | — | `0.45` | — |
| `loss_params.low_iou_thresh` | — | `0.3` | — |
| `loss_params.l1_tiny_soften` | — | `0.2` | — |
| `loss_params.tiny_tau` | — | `0.03125` | — |
| `loss_params.vargrad_strength` | — | `0.35` | — |
| `loss_params.vargrad_momentum` | — | `0.98` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossVBGK](../ultralytics/utils/loss_plugins/vbgk_loss.py#L49) · `RTDETRDetectionLossVBGK(*args, vbl_a_start=0.0, vbl_a_max=0.05, vbl_start_epoch=40, vbl_full_epoch=180, gca_margin=0.35, gca_pow=0.2, gca_start_epoch=5, gca_full_epoch=25, class_counts=None, rank_gain=0.4, rank_kappa=2.5, rank_delta_iou=0.08, rank_margin_scale=0.3, rank_pos_min_iou=0.5, rank_fp_max_iou=0.35, rank_fp_min_score=0.15, rank_max_fps_per_class=32, rank_start_epoch=8, rank_full_epoch=30, low_iou_center_gain=0.45, low_iou_thresh=0.3, l1_tiny_soften=0.2, tiny_tau=0.03125, vargrad_strength=0.35, vargrad_momentum=0.98, **kwargs)` · `forward`, `_get_loss`, `_get_loss_class`, `_get_loss_bbox` 由本类实现。

#### YAML-175

**WHRatioAux** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-WHRatioAux.yaml)

- **设计与用途。** 有界宽高比辅助损失（末层常规匹配框）：1–10 epoch 原生、11–40 ramp、40+ 全量 lambda；原生 VFL/L1/GIoU、匹配、编码器/中间与 DN 损失全保留。
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** FSV7 + bounded width/height ratio auxiliary loss on final ordinary matches. / All native VFL/L1/GIoU, matching, encoder/intermediate and DN losses retained. / Epochs 1-10: native; 11-40: ramp; epoch 40 onwards: full lambda.

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"wh_ratio_aux"` | — |
| `loss_params.lambda_max` | — | `1.0` | — |
| `loss_params.smooth_px` | — | `8.0` | — |
| `loss_params.size_full_px` | — | `16.0` | — |
| `loss_params.size_max_px` | — | `32.0` | — |
| `loss_params.huber_beta` | — | `0.1` | — |
| `loss_params.start_epoch` | — | `10` | — |
| `loss_params.full_epoch` | — | `40` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossWHRatioAux](../ultralytics/utils/loss_plugins/wh_ratio_aux_loss.py#L18) · `RTDETRDetectionLossWHRatioAux(*args, lambda_max=1.0, smooth_px=8.0, size_full_px=16.0, size_max_px=32.0, huber_beta=0.1, start_epoch=10, full_epoch=40, use_vfl=True, **kwargs)` · `forward`, `_get_loss` 由本类实现。

### 配置分组-5

**其他实现与复合变体（12）**

| 配置 | 文件 | 详情 |
| --- | --- | --- |
| AGGQA | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AGGQA.yaml) | [查看](#yaml-001) |
| CGQS | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-CGQS.yaml) | [查看](#yaml-088) |
| CLDM | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-CLDM.yaml) | [查看](#yaml-089) |
| DRCR | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DRCR.yaml) | [查看](#yaml-101) |
| FQRank | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-FQRank.yaml) | [查看](#yaml-121) |
| HybridO2M-DetachedIoU | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-HybridO2M-DetachedIoU.yaml) | [查看](#yaml-129) |
| LBCA | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-LBCA.yaml) | [查看](#yaml-141) |
| NSQ | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-NSQ.yaml) | [查看](#yaml-150) |
| P5x512 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-P5x512.yaml) | [查看](#yaml-151) |
| QGA | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-QGA.yaml) | [查看](#yaml-153) |
| SGM | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SGM.yaml) | [查看](#yaml-157) |
| SQSM | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SQSM.yaml) | [查看](#yaml-161) |

#### YAML-001

**AGGQA** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AGGQA.yaml)

- **设计与用途。** 交替组-全局 Query 注意力（VGGT, CVPR 2025 最佳论文交替式注意力的 query 侧迁移）：query 按当前参考点动态分配到 8x8 空间 cell（随层重算，邻域结构跟随框精修）→ cell 内稠密自注意力（重复/重叠竞争者聚集处）→ 每 cell 均值代表做小规模全注意力全局交换 → 零初始化门控广播回。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** RT-DETR + DSAWACGAv5 + P2SPDOKMFSV7 + AGGQA decoder innovation / (see ultralytics/nn/extra_modules/decoder_*.py)

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderAGGQA", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-AGGQA.yaml#L71) |

**实现入口与构造签名**

- [RTDETRDecoderAGGQA](../ultralytics/nn/extra_modules/decoder_aggqa.py#L100) · 构造参数由父类继承。

#### YAML-088

**CGQS** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-CGQS.yaml)

- **设计与用途。** Centerness 引导 top-300 查询选择：编码器候选排序从"仅类别置信度"改为"类别置信度 × 预测 centerness"——拥挤航拍场景中心度直接抑制边缘低质量候选占坑；AIFI 与解码层保持基线。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** Third change: centerness-guided top-300 query selection (CG-QS). / AIFI and the decoder layers are identical to the two-innovation baseline.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderCGQS", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-CGQS.yaml#L71) |

**实现入口与构造签名**

- [RTDETRDecoderCGQS](../ultralytics/nn/extra_modules/decoder_cgqs.py#L15) · `RTDETRDecoderCGQS(*args, **kwargs)` · `forward`, `_get_decoder_input` 由本类实现。

#### YAML-089

**CLDM** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-CLDM.yaml)

- **设计与用途。** 跨层检测记忆（SAM 2/3 memory attention 迁移到解码器深度轴）：固定容量 64 的记忆库存置信度 >tau=0.3 的（detach）query 快照，更深的解码层经小型门控交叉注意力检索这批证据——浅层曾判别性的部分遮挡目标 query 不被深层重叠邻居"拖走"。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** RT-DETR + DSAWACGAv5 + P2SPDOKMFSV7 + CLDM decoder innovation / (see ultralytics/nn/extra_modules/decoder_*.py)

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderCLDM", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-CLDM.yaml#L71) |

**实现入口与构造签名**

- [RTDETRDecoderCLDM](../ultralytics/nn/extra_modules/decoder_cldm.py#L104) · 构造参数由父类继承。

#### YAML-101

**DRCR** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DRCR.yaml)

- **设计与用途。** Delta 规则交叉读取（Gated DeltaNet, ICLR 2025）：多尺度 token 按 Morton 序分块（chunk=64），per-head 矩阵状态 S 用**精确闭式 delta 规则**逐步更新（A=tril(diag(beta)KK^T,−1)；W=(I+A)⁻¹(beta·K)；Vc=后缀校正；S=gamma·SP+(beta·K)^T·Vc）——冗余背景 token 在状态空间互相**覆写**（隐式证据去重），孤立小目标证据存活；数据相关门 gamma 控制遗忘；scan_heads=4。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderDRCR", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DRCR.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoderDRCR](../ultralytics/nn/extra_modules/decoder_drcr.py#L305) · 构造参数由父类继承。

#### YAML-121

**FQRank** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-FQRank.yaml)

- **设计与用途。** 末层定位质量反哺编码器排序：最终层匹配框的定位质量（IoU）作为 teacher 信号，训练编码器候选分数头的排序——修"enc top-300 选择只看分类分、错放定位好的候选"的排序失配；结构零改动（标准 AIFI + 原损失）。
- **改动范围。** 模型头或融合、顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderFQRank", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-FQRank.yaml#L69) |

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `fqrank_params` | — | `{"alpha_max": 0.5, "ramp_fraction": 0.2, "explore_max": 0.1, "explore_end": 0.5, "quality_weight": 0.1, "teacher": "final", "detach_quality_features": false}` | — |

**实现入口与构造签名**

- [RTDETRDecoderFQRank](../ultralytics/nn/extra_modules/decoder_fqrank.py#L14) · `RTDETRDecoderFQRank(*args, **kwargs)` · `forward`, `_get_decoder_input` 由本类实现。

#### YAML-129

**HybridO2M-DetachedIoU** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-HybridO2M-DetachedIoU.yaml)

- **设计与用途。** **混合 O2M 训练组 + Detached 对齐 IoU 头**双组件（Base AIFI 版，与 BlockSparse 互斥）：[1] 训练期隔离的一对多 query 组（o2m_queries=300，75% 来自 F3 小目标网格 + 25% F4–F5，经 3-way attn_mask 与主组隔离），小目标（<32px）最多 o2m_k=4 个正副本、大目标 2 个，推理/导出零开销；[2] detach 的框对齐 IoU 头（iou_alpha=0.35, iou_weight=1.0）给匹配框补一路质量回归。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** Supervision & Quality-Calibration Track (Base AIFI + Hybrid O2M + Detached IoU Head) / Built strictly on Base AIFI [1024, 8] (mutually exclusive with AIFI_BlockSparse): / 1. Hybrid O2M Training Group (o2m_queries=300, o2m_weight=0.35, o2m_k=4): / - Runs an isolated one-to-many query group (75% F3 small-object grid, 25% F4-F5)

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderHybridIoU", ["nc", 256, 300, 4, 8, 3, 300, 0.35, 4, 0.35, 1.0, 20]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-HybridO2M-DetachedIoU.yaml#L56) |

**实现入口与构造签名**

- [RTDETRDecoderHybridIoU](../ultralytics/nn/extra_modules/decoder_hybrid_iou.py#L169) · `RTDETRDecoderHybridIoU(nc, ch, hd=256, nq=300, ndp=4, nh=8, ndl=3, o2m_queries=300, o2m_weight=0.35, o2m_k=4, iou_alpha=0.35, iou_weight=1.0, warmup_epochs=20)` · `forward` 由本类实现。

#### YAML-141

**LBCA** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-LBCA.yaml)

- **设计与用途。** 潜在瓶颈交叉注意力（MLA/TransMLA, NeurIPS 2025 迁移）：全部多尺度 token 经 slot-assignment softmax 软压缩到 256 个潜在槽位，query 只与潜 token 交互（O(N·L) 替代 O(N·T)）；低秩压缩偏向抹掉孤立弱证据（小目标），故压缩残差 \／\／v−A^T C\／\／ 最大的 top-192 token 经零初始化门控稀疏旁路绕过瓶颈直连。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderLBCA", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-LBCA.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoderLBCA](../ultralytics/nn/extra_modules/decoder_lbca.py#L170) · 构造参数由父类继承。

#### YAML-150

**NSQ** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-NSQ.yaml)

- **设计与用途。** 原生稀疏 Query 注意力（ACL 2025 最佳论文 NSA 三分支迁移）：select——每 query 只 attend 预测框 IoU top-16 的竞争者（真正需要互相去重的对）；compress——4x4 网格池化区域摘要 token（全局饱和上下文）；local——Morton 扫描序 12 窗口（空间邻域）；三分支经可学习 per-query softmax 门融合。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** RT-DETR + DSAWACGAv5 + P2SPDOKMFSV7 + NSQ decoder innovation / (see ultralytics/nn/extra_modules/decoder_*.py)

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderNSQ", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-NSQ.yaml#L71) |

**实现入口与构造签名**

- [RTDETRDecoderNSQ](../ultralytics/nn/extra_modules/decoder_nsq.py#L146) · 构造参数由父类继承。

#### YAML-151

**P5x512** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-P5x512.yaml)

- **设计与用途。** P5 stage 加宽（配合 P5 input_proj 输入 512→256）：AIFI 输入 token 数不变（仍 20x20），纯通道宽度维度实验——验证更高容量 P5 语义对 400-token 全局交互的增益（单独跑 + 与 BlockSparse 组合跑，见 AIFI-BlockSparse-P5x512）。
- **改动范围。** 骨干。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** P5: 512->256 (input_proj.2)
- **源码中的文献线索。** (FLatten: Vision Transformer using Focused Linear Attention, ICCV 2023)

**骨干层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L7 `[-1, 1, "Conv", [384, 3, 2]]` | L7 `[-1, 1, "Conv", [512, 3, 2]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-P5x512.yaml#L39) |
| L8 `[-1, 3, "C2f_DSAWACGA_v5", [384]]` | L8 `[-1, 3, "C2f_DSAWACGA_v5", [512]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-P5x512.yaml#L40) |

**实现入口与构造签名**

- [Conv](../ultralytics/nn/extra_modules/SFSConv.py#L18) · `Conv(c1, c2, k=1, s=1, p=None, g=1, d=1, act=True)` · `forward` 由本类实现。
- [Conv](../ultralytics/nn/extra_modules/mhafyolo.py#L15) · `Conv(in_channels, out_channels, kernel_size=1, stride=1, groups=1, bias=False)` · `forward` 由本类实现。
- [Conv](../ultralytics/nn/modules/conv.py#L23) · `Conv(c1, c2, k=1, s=1, p=None, g=1, d=1, act=True)` · `forward` 由本类实现。
- [C2f_DSAWACGA_v5](../ultralytics/nn/extra_modules/dsawacga_v5.py#L281) · `C2f_DSAWACGA_v5(c1, c2, n=1, shortcut=False, g=1, e=0.5)`

#### YAML-153

**QGA** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-QGA.yaml)

- **设计与用途。** Query Gram 锚定正则（DINOv3 Gram Anchoring 的 label-free 变体，仅训练、零推理成本）：缓存各层 (feature, box) 对，惩罚预测框高重叠（IoU>0.5 竞争对）query 之间的特征相似度（hinge margin=0.3），保持成对相似度结构可分——密集场景重复抑制的表征结构保鲜；损失经 route_qga_loss 汇入总损失。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** RT-DETR + DSAWACGAv5 + P2SPDOKMFSV7 + QGA decoder innovation / (see ultralytics/nn/extra_modules/decoder_*.py)

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderQGA", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-QGA.yaml#L71) |

**实现入口与构造签名**

- [RTDETRDecoderQGA](../ultralytics/nn/extra_modules/decoder_qga.py#L66) · 构造参数由父类继承。

#### YAML-157

**SGM** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SGM.yaml)

- **设计与用途。** 惊讶门控记忆交叉注意力（Titans, NeurIPS 2025）：Morton（Z-order）序上块循环构建记忆 M（可学习持久槽位播种），token 先读记忆得预测上下文，归一化失配 \／\／token−read\／\／ 即"惊讶度"——孤立小目标证据（上下文预测不了）强写入、冗余背景（可预测）衰减；读侧用无投影 cosine 注意力（归一化 token×槽位+可学习温度），整解码器增量控制在 ~3 GFLOPs 内（48 slots）。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderSGM", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SGM.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoderSGM](../ultralytics/nn/extra_modules/decoder_sgm.py#L173) · 构造参数由父类继承。

#### YAML-161

**SQSM** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SQSM.yaml)

- **设计与用途。** 空间有序 Query 状态空间建模（Vision Mamba ICML 2024 + ZigMa ECCV 2024）：query 按参考点中心 Morton 码排序使 2D 近邻变 1D 近邻，再过输入依赖双向选择性 SSM；邻域差分门给出显式"我与空间前驱有何不同"信号，辅助密集航拍场景去重；纯 PyTorch（无 mamba_ssm 依赖），d_state=16。
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** RT-DETR + DSAWACGAv5 + P2SPDOKMFSV7 + SQSM decoder innovation / (see ultralytics/nn/extra_modules/decoder_*.py)

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderSQSM", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-SQSM.yaml#L71) |

**实现入口与构造签名**

- [RTDETRDecoderSQSM](../ultralytics/nn/extra_modules/decoder_sqsm.py#L110) · 构造参数由父类继承。

### 配置分组-6

**X 系列配置与组合（99）**

| 配置 | 文件 | 详情 |
| --- | --- | --- |
| X001-QID | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X001-QID.yaml) | [查看](#yaml-176) |
| X002-NQ600 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X002-NQ600.yaml) | [查看](#yaml-177) |
| X003-ND200 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X003-ND200.yaml) | [查看](#yaml-178) |
| X004-FCW | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X004-FCW.yaml) | [查看](#yaml-179) |
| X005-HMix | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X005-HMix.yaml) | [查看](#yaml-180) |
| X006-AOS | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X006-AOS.yaml) | [查看](#yaml-181) |
| X007-DP | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X007-DP.yaml) | [查看](#yaml-182) |
| X008-CAS | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X008-CAS.yaml) | [查看](#yaml-183) |
| X009-EvalIdx2 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X009-EvalIdx2.yaml) | [查看](#yaml-184) |
| X010-LogN | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X010-LogN.yaml) | [查看](#yaml-185) |
| X011-IPC | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X011-IPC.yaml) | [查看](#yaml-186) |
| X012-LPE | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X012-LPE.yaml) | [查看](#yaml-187) |
| X013-ZOP | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X013-ZOP.yaml) | [查看](#yaml-188) |
| X014-NDP8 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X014-NDP8.yaml) | [查看](#yaml-189) |
| X015-NDL4 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X015-NDL4.yaml) | [查看](#yaml-190) |
| X016-LIQ | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X016-LIQ.yaml) | [查看](#yaml-191) |
| X017-BN15 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X017-BN15.yaml) | [查看](#yaml-192) |
| X018-GBR | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X018-GBR.yaml) | [查看](#yaml-193) |
| X019-CM1280 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X019-CM1280.yaml) | [查看](#yaml-194) |
| X020-CM768 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X020-CM768.yaml) | [查看](#yaml-195) |
| X021-ADrop01 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X021-ADrop01.yaml) | [查看](#yaml-196) |
| X022-H4 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X022-H4.yaml) | [查看](#yaml-197) |
| X023-H16 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X023-H16.yaml) | [查看](#yaml-198) |
| X024-TEMP1e3 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X024-TEMP1e3.yaml) | [查看](#yaml-199) |
| X025-AX2 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X025-AX2.yaml) | [查看](#yaml-200) |
| X026-SDrop01 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X026-SDrop01.yaml) | [查看](#yaml-201) |
| X027-HShare | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X027-HShare.yaml) | [查看](#yaml-202) |
| X028-BBR6 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X028-BBR6.yaml) | [查看](#yaml-203) |
| X029-VFLA05 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X029-VFLA05.yaml) | [查看](#yaml-204) |
| X030-PreNorm | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X030-PreNorm.yaml) | [查看](#yaml-205) |
| X031-MoE2 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X031-MoE2.yaml) | [查看](#yaml-206) |
| X032-DoRA | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X032-DoRA.yaml) | [查看](#yaml-207) |
| X033-DP01 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X033-DP01.yaml) | [查看](#yaml-208) |
| X034-FDrop | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X034-FDrop.yaml) | [查看](#yaml-209) |
| X035-NDL2 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X035-NDL2.yaml) | [查看](#yaml-210) |
| X036-NQ150 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X036-NQ150.yaml) | [查看](#yaml-211) |
| X037-CLS15 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X037-CLS15.yaml) | [查看](#yaml-212) |
| X038-GIOU15 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X038-GIOU15.yaml) | [查看](#yaml-213) |
| X039-ND50 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X039-ND50.yaml) | [查看](#yaml-214) |
| X040-PEOff | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X040-PEOff.yaml) | [查看](#yaml-215) |
| X041-DoRAH | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X041-DoRAH.yaml) | [查看](#yaml-216) |
| X042-LIQ600 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X042-LIQ600.yaml) | [查看](#yaml-217) |
| X043-QID600 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X043-QID600.yaml) | [查看](#yaml-218) |
| X044-ND200BN | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X044-ND200BN.yaml) | [查看](#yaml-219) |
| X045-CLSGIOU | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X045-CLSGIOU.yaml) | [查看](#yaml-220) |
| X046-TEMP1e5 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X046-TEMP1e5.yaml) | [查看](#yaml-221) |
| X047-DNw05 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X047-DNw05.yaml) | [查看](#yaml-222) |
| X048-NoDetach | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X048-NoDetach.yaml) | [查看](#yaml-223) |
| X049-CM2048 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X049-CM2048.yaml) | [查看](#yaml-224) |
| X050-NDL6 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X050-NDL6.yaml) | [查看](#yaml-225) |
| X051-BS-CM768 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X051-BS-CM768.yaml) | [查看](#yaml-226) |
| X052-BS-H4 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X052-BS-H4.yaml) | [查看](#yaml-227) |
| X053-BS-H16 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X053-BS-H16.yaml) | [查看](#yaml-228) |
| X054-SiLU | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X054-SiLU.yaml) | [查看](#yaml-229) |
| X055-NegG3 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X055-NegG3.yaml) | [查看](#yaml-230) |
| X056-LS01 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X056-LS01.yaml) | [查看](#yaml-231) |
| X057-PScale | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X057-PScale.yaml) | [查看](#yaml-232) |
| X058-QKV05 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X058-QKV05.yaml) | [查看](#yaml-233) |
| X059-ND300 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X059-ND300.yaml) | [查看](#yaml-234) |
| X060-BS-NQ600 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X060-BS-NQ600.yaml) | [查看](#yaml-235) |
| X061-DoRA1 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X061-DoRA1.yaml) | [查看](#yaml-236) |
| X062-EncDoRA | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X062-EncDoRA.yaml) | [查看](#yaml-237) |
| X063-QClamp | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X063-QClamp.yaml) | [查看](#yaml-238) |
| X064-AttnLN | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X064-AttnLN.yaml) | [查看](#yaml-239) |
| X065-QScale | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X065-QScale.yaml) | [查看](#yaml-240) |
| X066-BS-LIQ | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X066-BS-LIQ.yaml) | [查看](#yaml-241) |
| X067-QID-ND200 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X067-QID-ND200.yaml) | [查看](#yaml-242) |
| X068-SmoothL1 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X068-SmoothL1.yaml) | [查看](#yaml-243) |
| X069-GLUFFN | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X069-GLUFFN.yaml) | [查看](#yaml-244) |
| X070-BS-QID | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X070-BS-QID.yaml) | [查看](#yaml-245) |
| X071-BS-DoRA | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X071-BS-DoRA.yaml) | [查看](#yaml-246) |
| X072-BS-QClamp | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X072-BS-QClamp.yaml) | [查看](#yaml-247) |
| X073-BS-SiLU | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X073-BS-SiLU.yaml) | [查看](#yaml-248) |
| X074-BS-DP | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X074-BS-DP.yaml) | [查看](#yaml-249) |
| X075-FCWCAS | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X075-FCWCAS.yaml) | [查看](#yaml-250) |
| X076-HeadTemp | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X076-HeadTemp.yaml) | [查看](#yaml-251) |
| X077-CrossScale | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X077-CrossScale.yaml) | [查看](#yaml-252) |
| X078-SizeQ | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X078-SizeQ.yaml) | [查看](#yaml-253) |
| X079-FFNSiLU | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X079-FFNSiLU.yaml) | [查看](#yaml-254) |
| X080-BS-NDP8 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X080-BS-NDP8.yaml) | [查看](#yaml-255) |
| X081-BS-FCW | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X081-BS-FCW.yaml) | [查看](#yaml-256) |
| X082-BS-CAS | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X082-BS-CAS.yaml) | [查看](#yaml-257) |
| X083-BS-SizeQ | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X083-BS-SizeQ.yaml) | [查看](#yaml-258) |
| X084-BS-NegG | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X084-BS-NegG.yaml) | [查看](#yaml-259) |
| X085-BS-LS | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X085-BS-LS.yaml) | [查看](#yaml-260) |
| X086-BS-SL1 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X086-BS-SL1.yaml) | [查看](#yaml-261) |
| X087-BS-CLS15 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X087-BS-CLS15.yaml) | [查看](#yaml-262) |
| X088-BS-GIOU15 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X088-BS-GIOU15.yaml) | [查看](#yaml-263) |
| X089-BS-DNw | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X089-BS-DNw.yaml) | [查看](#yaml-264) |
| X090-BS-QScale | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X090-BS-QScale.yaml) | [查看](#yaml-265) |
| X092-BS-ND200 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X092-BS-ND200.yaml) | [查看](#yaml-266) |
| X093-BS-BN15 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X093-BS-BN15.yaml) | [查看](#yaml-267) |
| X094-BS-NDL4 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X094-BS-NDL4.yaml) | [查看](#yaml-268) |
| X095-BS-CM1280 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X095-BS-CM1280.yaml) | [查看](#yaml-269) |
| X096-BS-LIQ | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X096-BS-LIQ.yaml) | [查看](#yaml-270) |
| X097-BS-EvIdx2 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X097-BS-EvIdx2.yaml) | [查看](#yaml-271) |
| X098-BS-NQ600ND200 | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X098-BS-NQ600ND200.yaml) | [查看](#yaml-272) |
| X099-BS-XGBR | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X099-BS-XGBR.yaml) | [查看](#yaml-273) |
| X100-BS-XBBR | [YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X100-BS-XBBR.yaml) | [查看](#yaml-274) |

#### YAML-176

**X001-QID** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X001-QID.yaml)

- **设计与用途。** RTDETRDecoderXQID：对 enc_output 的 Linear 权重做正交初始化（+0 参数）。诊断驱动——2026-10 会话发现 300 个 query 内容向量 99.9% 相同（跨 query std≈0.001），自注意力在相同值上加权=恒等，query 侧改进早期全部失效；正交基最大化初始方向多样性。另留可选零初始化 per-query 抖动嵌入（默认关）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X001 D-QID 查询初始化多样化[C:query坍缩诊断]: tgt_head正交init, +0参数

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderXQID", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X001-QID.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoderXQID](../ultralytics/nn/extra_modules/decoder_xqid.py#L17) · `RTDETRDecoderXQID(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=100, label_noise_ratio=0.5, box_noise_scale=1.0, learnt_init_query=False, ortho_gain=1.0, use_jitter=False)` · `_get_decoder_input` 由本类实现。

#### YAML-177

**X002-NQ600** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X002-NQ600.yaml)

- **设计与用途。** 300→600，解码器参数第 3 位直接改（无需新 token）；配合 val/predict 端 max_det=600，扩容匹配上限
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X002 查询扩容[C]: nq 300->600, 配合val/predict max_det=600
- **源码中的文献线索。** https://github.com/ultralytics/yolov5/blob/0c8de3fca4a702f8ff5c435e67f378d1fce70243/models/tf.py#L307-L309 / See this PR for details: https://github.com/ultralytics/ultralytics/pull/1695

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 600, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X002-NQ600.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoder](../ultralytics/nn/modules/head.py#L172) · `RTDETRDecoder(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=100, label_noise_ratio=0.5, box_noise_scale=1.0, learnt_init_query=False)` · `forward`, `_get_decoder_input`, `_reset_parameters` 由本类实现。

#### YAML-178

**X003-ND200** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X003-ND200.yaml)

- **设计与用途。** 100→200（RTDETRDecoderXND200，仅改构造参数），训练期 DN 监督增密，推理零开销
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X003 去噪扩容[C]: nd 100->200, 训练期增密, 推理零开销

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderXND200", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X003-ND200.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoderXND200](../ultralytics/nn/extra_modules/decoder_xqid.py#L48) · `RTDETRDecoderXND200(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=200, **kw)`

#### YAML-179

**X004-FCW** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X004-FCW.yaml)

- **设计与用途。** 损失插件 xfcw（FRACAL, CVPR 2025，[A] 已核实）：VFL 正样本权重乘逐类因子 w_c=(f_max/f_c)^0.5，匹配代价 class 项同步加权；w≡1 等价基线。直击诊断 6（bicycle/awning-tricycle 最差类）。当前 weights 全 1 占位，需先跑 get_class_freq 统计再填
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X004 L-FCW 类频校准加权[A:FRACAL CVPR2025]: 正样本VFL权重乘逐类因子, w=1等价基线 / 建议权重: 先运行 get_class_freq 统计(见方案库MD), 再按 (f_max/f_c)^0.5 填入
- **仓库注释中的文献线索。** X004 L-FCW 类频校准加权[A:FRACAL CVPR2025]: 正样本VFL权重乘逐类因子, w=1等价基线

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"xfcw"` | — |
| `loss_params.weights` | — | `[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossXFCW](../ultralytics/utils/loss_plugins/xfcw_loss.py#L19) · `RTDETRDetectionLossXFCW(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, weights=None, **kw)` · `_get_loss_class` 由本类实现。

#### YAML-180

**X005-HMix** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X005-HMix.yaml)

- **设计与用途。** AIFI_XHMix：8 头输出经可学习 8×8 混合矩阵重组（恒等矩阵 + 非对角零门起步，+64 参数），头冗余/同质化时可学出互补组合
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X005 A-HMix 头混合注意力[B]: 8x8混合矩阵恒等+零门, +64

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_XHMix", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X005-HMix.yaml#L46) |

**实现入口与构造签名**

- [AIFI_XHMix](../ultralytics/nn/extra_modules/aifi_xhmix.py#L38) · `AIFI_XHMix(c1, cm=1024, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-181

**X006-AOS** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X006-AOS.yaml)

- **设计与用途。** AIFI_XAOS：注意力输出乘逐通道可学习门（ones 恒等起步，+512），呼应"少混合者赢"规律的可微调旋钮
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X006 A-AOS 注意力残差LayerScale[C]: ones恒等init, +512

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_XAOS", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X006-AOS.yaml#L46) |

**实现入口与构造签名**

- [AIFI_XAOS](../ultralytics/nn/extra_modules/aifi_xaos.py#L25) · `AIFI_XAOS(c1, cm=1024, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-182

**X007-DP** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X007-DP.yaml)

- **设计与用途。** RTDETRDecoderXDP：自定义解码层对每层输出残差 (out−in) 乘随机深度掩码，p 逐层线性递增（ndl=3 → [0, 0.05, 0.1]），治 val/cls 晚期过拟合（诊断 5），推理恒等
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X007 D-DP 逐层DropPath[C]: p=0~0.1递增, 推理零开销

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderXDP", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X007-DP.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoderXDP](../ultralytics/nn/extra_modules/decoder_xdp.py#L26) · `RTDETRDecoderXDP(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=100, label_noise_ratio=0.5, box_noise_scale=1.0, learnt_init_query=False, dp_max=0.1)`

#### YAML-183

**X008-CAS** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X008-CAS.yaml)

- **设计与用途。** 损失插件 xcas：cls 损失权重 1.0→0.5 线性退火（t0_ep=150 起、t1_ep=300 止，floor=0.5，ipe=1618 即 VisDrone 6471 图/batch4 的每轮迭代数），治 val/cls 从约 150 轮起的回升；T0 前逐位等价基线
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X008 L-CAS 分类损失晚期退火[C]: 1.0->0.5 @150~300轮, 治val/cls回升, T0前等价基线

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"xcas"` | — |
| `loss_params.t0_ep` | — | `150` | — |
| `loss_params.t1_ep` | — | `300` | — |
| `loss_params.floor` | — | `0.5` | — |
| `loss_params.ipe` | — | `1618` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossXCAS](../ultralytics/utils/loss_plugins/xcas_loss.py#L14) · `RTDETRDetectionLossXCAS(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, t0_ep=150, t1_ep=300, floor=0.5, ipe=1618, **kw)` · `forward` 由本类实现。

#### YAML-184

**X009-EvalIdx2** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X009-EvalIdx2.yaml)

- **设计与用途。** 追加参数 eval_idx=-2（[nc,256,300,4,8,3,1024,-2]），改用倒数第 2 层输出做评估——原生文档 6.5 的"免费实验"，零训练成本
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X009 eval_idx=-2[C]: 倒数第2层输出评估(文档6.5免费实验)
- **源码中的文献线索。** https://github.com/ultralytics/yolov5/blob/0c8de3fca4a702f8ff5c435e67f378d1fce70243/models/tf.py#L307-L309 / See this PR for details: https://github.com/ultralytics/ultralytics/pull/1695

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3, 1024, -2]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X009-EvalIdx2.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoder](../ultralytics/nn/modules/head.py#L172) · `RTDETRDecoder(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=100, label_noise_ratio=0.5, box_noise_scale=1.0, learnt_init_query=False)` · `forward`, `_get_decoder_input`, `_reset_parameters` 由本类实现。

#### YAML-185

**X010-LogN** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X010-LogN.yaml)

- **设计与用途。** RTDETRDecoderXLogN（LogN, IJCV 2024，[A] 已核实）：每个 dec_score_head 外包 LogNWrap，logits×scale+shift 逐类仿射（ones/zeros 恒等起步，+2nc），长尾类间得分幅度校准
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X010 D-LogN 逐类logit归一化[A:LogN IJCV2024]: 恒等init, +2nc

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderXLogN", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X010-LogN.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoderXLogN](../ultralytics/nn/extra_modules/decoder_xdp.py#L60) · `RTDETRDecoderXLogN(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=100, label_noise_ratio=0.5, box_noise_scale=1.0, learnt_init_query=False)`

#### YAML-186

**X011-IPC** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X011-IPC.yaml)

- **设计与用途。** AIFI_XIPC：S5 特征进注意力前经零门控 3×3 深度卷积补一层局部 token 结构（概念谱系 Early Convolutions Help Transformers See Better，2022 超时效窗降级 [C]）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X011 A-IPC 输入预条件化[C]: 3x3dw零门控+231

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_XIPC", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X011-IPC.yaml#L46) |

**实现入口与构造签名**

- [AIFI_XIPC](../ultralytics/nn/extra_modules/aifi_xipc.py#L25) · `AIFI_XIPC(c1, cm=1024, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-187

**X012-LPE** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X012-LPE.yaml)

- **设计与用途。** AIFI_XLPE：在固定 sincos PE 外追加因子化可学习残差 PE = A@B（400×r @ r×C，rank 16），gamma 零门控起步，非 20×20 尺寸线性插值，约 +11K 参数
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X012 A-LPE 低秩可学习PE残差[C]: 因子化+零门+11K

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_XLPE", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X012-LPE.yaml#L46) |

**实现入口与构造签名**

- [AIFI_XLPE](../ultralytics/nn/extra_modules/aifi_xlpe.py#L15) · `AIFI_XLPE(c1, cm=1024, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False, max_tokens=400, rank=16)` · `forward` 由本类实现。

#### YAML-188

**X013-ZOP** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X013-ZOP.yaml)

- **设计与用途。** AIFI_XZOP：out_proj 零初始化，第 0 步注意力支路输出恰为 0（AIFI 退化为纯 FFN 层），注意力权重随训练从零生长；+0 参数，与标量门控的优化景观不同
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X013 A-ZOP 注意力静默起步[C]: out_proj零init+0

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_XZOP", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X013-ZOP.yaml#L46) |

**实现入口与构造签名**

- [AIFI_XZOP](../ultralytics/nn/extra_modules/aifi_xzop.py#L27) · `AIFI_XZOP(c1, cm=1024, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-189

**X014-NDP8** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X014-NDP8.yaml)

- **设计与用途。** ndp 4→8（解码器第 4 位参数），每个 query 每层采样点翻倍，增强形变注意力空间覆盖
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X014 D-NDP8 交叉注意力采样点4->8[C:文档5.1]
- **源码中的文献线索。** https://github.com/ultralytics/yolov5/blob/0c8de3fca4a702f8ff5c435e67f378d1fce70243/models/tf.py#L307-L309 / See this PR for details: https://github.com/ultralytics/ultralytics/pull/1695

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 8, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X014-NDP8.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoder](../ultralytics/nn/modules/head.py#L172) · `RTDETRDecoder(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=100, label_noise_ratio=0.5, box_noise_scale=1.0, learnt_init_query=False)` · `forward`, `_get_decoder_input`, `_reset_parameters` 由本类实现。

#### YAML-190

**X015-NDL4** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X015-NDL4.yaml)

- **设计与用途。** ndl 3→4，容量加深
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X015 D-NDL4 解码器层数3->4[C:文档6.1]
- **源码中的文献线索。** https://github.com/ultralytics/yolov5/blob/0c8de3fca4a702f8ff5c435e67f378d1fce70243/models/tf.py#L307-L309 / See this PR for details: https://github.com/ultralytics/ultralytics/pull/1695

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 4]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X015-NDL4.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoder](../ultralytics/nn/modules/head.py#L172) · `RTDETRDecoder(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=100, label_noise_ratio=0.5, box_noise_scale=1.0, learnt_init_query=False)` · `forward`, `_get_decoder_input`, `_reset_parameters` 由本类实现。

#### YAML-191

**X016-LIQ** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X016-LIQ.yaml)

- **设计与用途。** RTDETRDecoderXLIQ：learnt_init_query=True，启用原生从未打开的可学习初始 query（与 encoder top-k 选择混合）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X016 D-LIQ 可学习初始query[C:文档1.3]

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderXLIQ", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X016-LIQ.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoderXLIQ](../ultralytics/nn/extra_modules/decoder_xcfg.py#L11) · `RTDETRDecoderXLIQ(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=100, **kw)`

#### YAML-192

**X017-BN15** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X017-BN15.yaml)

- **设计与用途。** box_noise_scale 1.0→1.5、label_noise_ratio 0.5→0.7（RTDETRDecoderXBN15），小目标定位鲁棒性 + 治分类过拟合
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X017 D-BN15 box噪声1.5/label噪声0.7[C:文档3.2/3.3]

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderXBN15", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X017-BN15.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoderXBN15](../ultralytics/nn/extra_modules/decoder_xcfg.py#L22) · `RTDETRDecoderXBN15(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=100, **kw)`

#### YAML-193

**X018-GBR** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X018-GBR.yaml)

- **设计与用途。** 损失插件 xgbr：loss_gain['giou'] 2→3，定位分支整体加权（度量不动，只调权重）
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X018 L-GBR GIoU增益2->3[C]: 定位分支加权, 度量不动; giou_gain=2等价基线

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"xgbr"` | — |
| `loss_params.giou_gain` | — | `3.0` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossXGBR](../ultralytics/utils/loss_plugins/xgbr_loss.py#L10) · `RTDETRDetectionLossXGBR(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, giou_gain=3.0, **kw)`

#### YAML-194

**X019-CM1280** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X019-CM1280.yaml)

- **设计与用途。** AIFI cm 1024→1280，容量探针（正向一格）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X019 A-CM1280 FFN隐层1024->1280[C:容量探针]

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI", [1280, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X019-CM1280.yaml#L46) |

**实现入口与构造签名**

- [AIFI](../ultralytics/nn/modules/transformer.py#L74) · `AIFI(c1, cm=2048, num_heads=8, dropout=0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-195

**X020-CM768** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X020-CM768.yaml)

- **设计与用途。** AIFI cm 1024→768，效率探针（反向一格）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X020 A-CM768 FFN隐层1024->768[C:效率探针]

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI", [768, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X020-CM768.yaml#L46) |

**实现入口与构造签名**

- [AIFI](../ultralytics/nn/modules/transformer.py#L74) · `AIFI(c1, cm=2048, num_heads=8, dropout=0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-196

**X021-ADrop01** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X021-ADrop01.yaml)

- **设计与用途。** AIFI_XADrop：MHA 内 dropout 0→0.1，正则探针
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X021 A-ADrop01 注意力dropout0.1[C]

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_XADrop", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X021-ADrop01.yaml#L46) |

**实现入口与构造签名**

- [AIFI_XADrop](../ultralytics/nn/extra_modules/aifi_xmisc.py#L32) · `AIFI_XADrop(c1, cm=1024, num_heads=8)` · `forward` 由本类实现。

#### YAML-197

**X022-H4** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X022-H4.yaml)

- **设计与用途。** AIFI 头数 8→4（同参数量，改变每头子空间维度）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X022 A-H4 头数8->4[C]

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI", [1024, 4]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X022-H4.yaml#L46) |

**实现入口与构造签名**

- [AIFI](../ultralytics/nn/modules/transformer.py#L74) · `AIFI(c1, cm=2048, num_heads=8, dropout=0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-198

**X023-H16** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X023-H16.yaml)

- **设计与用途。** AIFI 头数 8→16
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X023 A-H16 头数8->16[C]

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI", [1024, 16]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X023-H16.yaml#L46) |

**实现入口与构造签名**

- [AIFI](../ultralytics/nn/modules/transformer.py#L74) · `AIFI(c1, cm=2048, num_heads=8, dropout=0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-199

**X024-TEMP1e3** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X024-TEMP1e3.yaml)

- **设计与用途。** AIFI_XTemp：位置编码温度 1e4→1e3（更高频 PE，探针一端）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X024 A-TEMP1e3 sincos温度1e3[C]

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_XTemp", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X024-TEMP1e3.yaml#L46) |

**实现入口与构造签名**

- [AIFI_XTemp](../ultralytics/nn/extra_modules/aifi_xmisc.py#L52) · `AIFI_XTemp(c1, cm=1024, num_heads=8, temperature=1000.0)` · `forward` 由本类实现。

#### YAML-200

**X025-AX2** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X025-AX2.yaml)

- **设计与用途。** 叠加两个 AIFI 层（10、10b），后续所有索引整体后移（CCFFP2V7 取第 17 层等），"位置 8 组合拳"：在 S5 上连做两轮全局注意力
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 17 层。
- **YAML 补充说明。** X025 A-X2 双层AIFI[C:位置8组合拳]

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| — | L10 `[-1, 1, "AIFI", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X025-AX2.yaml#L46) |
| L17 `[[2, 4, 16], 1, "CCFFP2V7", [256, 128]]` | L18 `[[2, 4, 17], 1, "CCFFP2V7", [256, 128]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X025-AX2.yaml#L59) |
| L19 `[[-1, 16], 1, "Concat", [1]]` | L20 `[[-1, 17], 1, "Concat", [1]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X025-AX2.yaml#L63) |
| L22 `[[-1, 11], 1, "Concat", [1]]` | L23 `[[-1, 12], 1, "Concat", [1]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X025-AX2.yaml#L68) |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L25 `[[18, 21, 24], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X025-AX2.yaml#L71) |

**实现入口与构造签名**

- [AIFI](../ultralytics/nn/modules/transformer.py#L74) · `AIFI(c1, cm=2048, num_heads=8, dropout=0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-201

**X026-SDrop01** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X026-SDrop01.yaml)

- **设计与用途。** RTDETRDecoderXSD：解码器 dropout 0→0.1（仅改构造参数，FFN/注意力内统一生效）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X026 D-SDrop01 解码器dropout0.1[C]

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderXSD", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X026-SDrop01.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoderXSD](../ultralytics/nn/extra_modules/decoder_xmisc.py#L12) · `RTDETRDecoderXSD(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.1, act=nn.ReLU(), nd=100, **kw)`

#### YAML-202

**X027-HShare** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X027-HShare.yaml)

- **设计与用途。** RTDETRDecoderXHS：各层 dec_bbox_head/dec_score_head 全部指向第 0 层实例，层间共享头，参数大降、以容量换正则
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X027 D-HShare 各层检测头共享[C]

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderXHS", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X027-HShare.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoderXHS](../ultralytics/nn/extra_modules/decoder_xmisc.py#L22) · `RTDETRDecoderXHS(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=100, **kw)`

#### YAML-203

**X028-BBR6** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X028-BBR6.yaml)

- **设计与用途。** 损失插件 xbbr：bbox_gain 5→6
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X028 L-BBR6 L1增益5->6[C]

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"xbbr"` | — |
| `loss_params.bbox_gain` | — | `6.0` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossXBBR](../ultralytics/utils/loss_plugins/xmisc_loss.py#L15) · `RTDETRDetectionLossXBBR(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, bbox_gain=6.0, **kw)`

#### YAML-204

**X029-VFLA05** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X029-VFLA05.yaml)

- **设计与用途。** 损失插件 xvfla：VFL 负样本 alpha 0.75→0.5（降低负样本压制强度）
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X029 L-VFLA05 VFL负样本alpha0.75->0.5[C]

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"xvfla"` | — |
| `loss_params.neg_alpha` | — | `0.5` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossXVFLA](../ultralytics/utils/loss_plugins/xmisc_loss.py#L25) · `RTDETRDetectionLossXVFLA(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, neg_alpha=0.5, **kw)` · `_get_loss_class` 由本类实现。

#### YAML-205

**X030-PreNorm** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X030-PreNorm.yaml)

- **设计与用途。** AIFI_XPre：normalize_before=True，pre-norm 拓扑（原生开关从未启用，训练稳定性探针）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X030 A-PreNorm pre-norm拓扑[C]

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_XPre", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X030-PreNorm.yaml#L46) |

**实现入口与构造签名**

- [AIFI_XPre](../ultralytics/nn/extra_modules/aifi_xmisc.py#L42) · `AIFI_XPre(c1, cm=1024, num_heads=8)` · `forward` 由本类实现。

#### YAML-206

**X031-MoE2** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X031-MoE2.yaml)

- **设计与用途。** AIFI_XMoE2：原 FFN（E1）保留 + 窄专家 E2（256 宽），逐 token sigmoid 路由 r(x)，out=(1-g·r)·E1+g·r·E2，g 零初始化；+约 131K。借用 ECCV24 检测 MoE-FFN 概念（[B] 待核实）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X031 A-MoE2 逐token软路由双专家FFN[B:ECCV24 MoE-FFN概念]: +131K, g零门
- **仓库注释中的文献线索。** X031 A-MoE2 逐token软路由双专家FFN[B:ECCV24 MoE-FFN概念]: +131K, g零门

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_XMoE2", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X031-MoE2.yaml#L46) |

**实现入口与构造签名**

- [AIFI_XMoE2](../ultralytics/nn/extra_modules/aifi_xmoe.py#L18) · `AIFI_XMoE2(c1, cm=1024, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False, expert2_dim=256)` · `forward` 由本类实现。

#### YAML-207

**X032-DoRA** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X032-DoRA.yaml)

- **设计与用途。** AIFI_XDoRA：FFN fc2 权重按输出分解为幅值 m（可学，初始化为当前列范数）与方向 W/‖W‖，恒等起步、+256 参数；DoRA（ICML24 Oral）适配器思想向全量训练的原则迁移
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X032 A-DoRA FFN输出幅向解耦[A:DoRA ICML24 Oral]: 幅值可学+256, 恒等init

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_XDoRA", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X032-DoRA.yaml#L46) |

**实现入口与构造签名**

- [AIFI_XDoRA](../ultralytics/nn/extra_modules/aifi_xdora.py#L29) · `AIFI_XDoRA(c1, cm=1024, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-208

**X033-DP01** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X033-DP01.yaml)

- **设计与用途。** AIFI_XDP01：AIFI 残差支路 DropPath 0.1，训练期随机整支丢弃，eval 恒等（推理零开销）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X033 A-DP01 AIFI残差DropPath0.1[C]: 推理恒等

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_XDP01", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X033-DP01.yaml#L46) |

**实现入口与构造签名**

- [AIFI_XDP01](../ultralytics/nn/extra_modules/aifi_xreg.py#L16) · `AIFI_XDP01(c1, cm=1024, num_heads=8, dp=0.1)` · `forward` 由本类实现。

#### YAML-209

**X034-FDrop** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X034-FDrop.yaml)

- **设计与用途。** AIFI_XFDrop：FFN 隐层 dropout 0→0.1
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X034 A-FDrop FFN隐层dropout0.1[C]

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_XFDrop", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X034-FDrop.yaml#L46) |

**实现入口与构造签名**

- [AIFI_XFDrop](../ultralytics/nn/extra_modules/aifi_xreg.py#L51) · `AIFI_XFDrop(c1, cm=1024, num_heads=8)` · `forward` 由本类实现。

#### YAML-210

**X035-NDL2** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X035-NDL2.yaml)

- **设计与用途。** ndl 3→2，效率探针
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X035 D-NDL2 解码器层数3->2[C:效率探针]
- **源码中的文献线索。** https://github.com/ultralytics/yolov5/blob/0c8de3fca4a702f8ff5c435e67f378d1fce70243/models/tf.py#L307-L309 / See this PR for details: https://github.com/ultralytics/ultralytics/pull/1695

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 2]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X035-NDL2.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoder](../ultralytics/nn/modules/head.py#L172) · `RTDETRDecoder(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=100, label_noise_ratio=0.5, box_noise_scale=1.0, learnt_init_query=False)` · `forward`, `_get_decoder_input`, `_reset_parameters` 由本类实现。

#### YAML-211

**X036-NQ150** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X036-NQ150.yaml)

- **设计与用途。** 300→150，效率探针：砍半查询数验证 300 是否冗余
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X036 D-NQ150 查询300->150[C:效率探针]
- **源码中的文献线索。** https://github.com/ultralytics/yolov5/blob/0c8de3fca4a702f8ff5c435e67f378d1fce70243/models/tf.py#L307-L309 / See this PR for details: https://github.com/ultralytics/ultralytics/pull/1695

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 150, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X036-NQ150.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoder](../ultralytics/nn/modules/head.py#L172) · `RTDETRDecoder(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=100, label_noise_ratio=0.5, box_noise_scale=1.0, learnt_init_query=False)` · `forward`, `_get_decoder_input`, `_reset_parameters` 由本类实现。

#### YAML-212

**X037-CLS15** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X037-CLS15.yaml)

- **设计与用途。** 损失插件 xgain：cls_gain 1→1.5（与 X008 反向：此处加强分类监督）
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X037 L-CLS15 分类增益1->1.5[C]

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"xgain"` | — |
| `loss_params.cls_gain` | — | `1.5` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossXGain](../ultralytics/utils/loss_plugins/xgain_loss.py#L10) · 仅定位到类声明，当前源码无法通过 Python 静态语法解析。

#### YAML-213

**X038-GIOU15** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X038-GIOU15.yaml)

- **设计与用途。** 损失插件 xgain：giou_gain 2→1.5（与 X018 反向：削弱定位权重）
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X038 L-GIOU15 GIoU增益2->1.5[C]

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"xgain"` | — |
| `loss_params.giou_gain` | — | `1.5` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossXGain](../ultralytics/utils/loss_plugins/xgain_loss.py#L10) · 仅定位到类声明，当前源码无法通过 Python 静态语法解析。

#### YAML-214

**X039-ND50** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X039-ND50.yaml)

- **设计与用途。** 100→50（RTDETRDecoderXND50），反向探针：验证 DN 组数与精度/速度的关系曲线方向
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X039 D-ND50 去噪100->50[C:反向探针]

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderXND50", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X039-ND50.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoderXND50](../ultralytics/nn/extra_modules/decoder_xcfg.py#L33) · `RTDETRDecoderXND50(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=50, **kw)`

#### YAML-215

**X040-PEOff** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X040-PEOff.yaml)

- **设计与用途。** AIFI_XPEOff：pos=None，无 PE 探针——诊断"在 S5 特征上 sincos PE 到底贡献多少"
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X040 A-PEOff 无位置编码探针[C:PE价值诊断]

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_XPEOff", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X040-PEOff.yaml#L46) |

**实现入口与构造签名**

- [AIFI_XPEOff](../ultralytics/nn/extra_modules/aifi_xreg.py#L72) · `AIFI_XPEOff(c1, cm=1024, num_heads=8)` · `forward` 由本类实现。

#### YAML-216

**X041-DoRAH** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X041-DoRAH.yaml)

- **设计与用途。** RTDETRDecoderXDoRAH（DoRA ICML24）：score 头输出权重做 _RowDoRA 行幅向解耦（幅值初始化=当前行范数，恒等起步），与 X032 同思想、落在解码器头
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X041 D-DoRAH 检测头幅向解耦[A:DoRA ICML24]: 恒等init

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderXDoRAH", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X041-DoRAH.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoderXDoRAH](../ultralytics/nn/extra_modules/decoder_xmisc.py#L51) · `RTDETRDecoderXDoRAH(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=100, **kw)`

#### YAML-217

**X042-LIQ600** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X042-LIQ600.yaml)

- **设计与用途。** RTDETRDecoderXLIQ + nq=600：可学习初始查询配 600 查询扩容
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X042 组合: 可学习初始query+nq600[C]

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderXLIQ", ["nc", 256, 600, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X042-LIQ600.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoderXLIQ](../ultralytics/nn/extra_modules/decoder_xcfg.py#L11) · `RTDETRDecoderXLIQ(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=100, **kw)`

#### YAML-218

**X043-QID600** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X043-QID600.yaml)

- **设计与用途。** RTDETRDecoderXQID + nq=600：正交初始化配 600 查询扩容（查询越多初始坍缩越严重，该组合直接检验"扩容前先治坍缩"假设）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X043 组合: 查询正交init+nq600[C]

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderXQID", ["nc", 256, 600, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X043-QID600.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoderXQID](../ultralytics/nn/extra_modules/decoder_xqid.py#L17) · `RTDETRDecoderXQID(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=100, label_noise_ratio=0.5, box_noise_scale=1.0, learnt_init_query=False, ortho_gain=1.0, use_jitter=False)` · `_get_decoder_input` 由本类实现。

#### YAML-219

**X044-ND200BN** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X044-ND200BN.yaml)

- **设计与用途。** RTDETRDecoderXND200BN：去噪 200 组 + box 噪声 1.5 + label 噪声 0.7，即 X003 与 X017 的叠加
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X044 组合: 去噪200+噪声增强[C]

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderXND200BN", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X044-ND200BN.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoderXND200BN](../ultralytics/nn/extra_modules/decoder_xcfg.py#L45) · `RTDETRDecoderXND200BN(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=200, **kw)`

#### YAML-220

**X045-CLSGIOU** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X045-CLSGIOU.yaml)

- **设计与用途。** 损失插件 xgain：cls_gain=1.5 + giou_gain=1.5 同时生效，X037+X038 叠加
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X045 组合: cls1.5+giou1.5[C]

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"xgain"` | — |
| `loss_params.cls_gain` | — | `1.5` | — |
| `loss_params.giou_gain` | — | `1.5` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossXGain](../ultralytics/utils/loss_plugins/xgain_loss.py#L10) · 仅定位到类声明，当前源码无法通过 Python 静态语法解析。

#### YAML-221

**X046-TEMP1e5** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X046-TEMP1e5.yaml)

- **设计与用途。** AIFI_XTemp + 显式参数 100000.0：温度 1e4→1e5（更低频 PE，探针另一端）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X046 A-TEMP1e5 PE温度1e5[C:另一端]

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_XTemp", [1024, 8, 100000.0]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X046-TEMP1e5.yaml#L46) |

**实现入口与构造签名**

- [AIFI_XTemp](../ultralytics/nn/extra_modules/aifi_xmisc.py#L52) · `AIFI_XTemp(c1, cm=1024, num_heads=8, temperature=1000.0)` · `forward` 由本类实现。

#### YAML-222

**X047-DNw05** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X047-DNw05.yaml)

- **设计与用途。** 损失插件 xdnw：所有 *_dn 键损失乘 dn_weight=0.5，假设 DN 监督过强挤占主匹配监督；1.0 等价基线
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X047 L-DNw05 去噪支路损失减半[C]

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"xdnw"` | — |
| `loss_params.dn_weight` | — | `0.5` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossXDNW](../ultralytics/utils/loss_plugins/xdnw_loss.py#L10) · `RTDETRDetectionLossXDNW(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, dn_weight=0.5, **kw)` · `forward` 由本类实现。

#### YAML-223

**X048-NoDetach** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X048-NoDetach.yaml)

- **设计与用途。** RTDETRDecoderXNoDetach：重写解码循环，层间 refer_bbox 不 detach，梯度贯穿"粗框→精调"链路的训练动力学探针
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X048 D-NoDetach 层间参考框不detach[C]

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderXNoDetach", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X048-NoDetach.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoderXNoDetach](../ultralytics/nn/extra_modules/decoder_xmisc.py#L65) · `RTDETRDecoderXNoDetach(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=100, **kw)`

#### YAML-224

**X049-CM2048** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X049-CM2048.yaml)

- **设计与用途。** AIFI cm 1024→2048（翻倍），容量极端探针
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X049 A-CM2048 FFN隐层翻倍[C:容量极端探针]

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI", [2048, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X049-CM2048.yaml#L46) |

**实现入口与构造签名**

- [AIFI](../ultralytics/nn/modules/transformer.py#L74) · `AIFI(c1, cm=2048, num_heads=8, dropout=0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-225

**X050-NDL6** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X050-NDL6.yaml)

- **设计与用途。** ndl 3→6，容量网格补全（回到原版 RT-DETR 6 层）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X050 D-NDL6 解码器6层[C:容量网格补全]
- **源码中的文献线索。** https://github.com/ultralytics/yolov5/blob/0c8de3fca4a702f8ff5c435e67f378d1fce70243/models/tf.py#L307-L309 / See this PR for details: https://github.com/ultralytics/ultralytics/pull/1695

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 6]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X050-NDL6.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoder](../ultralytics/nn/modules/head.py#L172) · `RTDETRDecoder(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=100, label_noise_ratio=0.5, box_noise_scale=1.0, learnt_init_query=False)` · `forward`, `_get_decoder_input`, `_reset_parameters` 由本类实现。

#### YAML-226

**X051-BS-CM768** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X051-BS-CM768.yaml)

- **设计与用途。** BlockSparse cm 1024→768（效率端；对照第一批 X020 的标准 AIFI 版）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X051 冠军BlockSparse+FFN 768[C:冠军超参探针]
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [768, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X051-BS-CM768.yaml#L46) |

**实现入口与构造签名**

- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-227

**X052-BS-H4** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X052-BS-H4.yaml)

- **设计与用途。** BlockSparse 头数 8→4（对照 X022）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X052 冠军BlockSparse+4头[C]
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 4]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X052-BS-H4.yaml#L46) |

**实现入口与构造签名**

- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-228

**X053-BS-H16** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X053-BS-H16.yaml)

- **设计与用途。** BlockSparse 头数 8→16（对照 X023）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X053 冠军BlockSparse+16头[C]
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 16]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X053-BS-H16.yaml#L46) |

**实现入口与构造签名**

- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-229

**X054-SiLU** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X054-SiLU.yaml)

- **设计与用途。** 解码器激活函数 GELU→SiLU（单点替换）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X054 D-SiLU 解码器FFN激活SiLU[C]

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderXSiLU", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X054-SiLU.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoderXSiLU](../ultralytics/nn/extra_modules/decoder_xcfg.py#L68) · `RTDETRDecoderXSiLU(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=None, nd=100, **kw)`

#### YAML-230

**X055-NegG3** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X055-NegG3.yaml)

- **设计与用途。** VFL 负样本 gamma 2→3（更强难负样本聚焦；区别于 X029 动的是 alpha）
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X055 L-NegG3 VFL负样本gamma2->3[C]

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"xnegg"` | — |
| `loss_params.neg_gamma` | — | `3.0` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossXNegG](../ultralytics/utils/loss_plugins/xb6_loss.py#L14) · `RTDETRDetectionLossXNegG(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, alpha=0.75, neg_gamma=3.0, **kw)` · `_get_loss_class` 由本类实现。

#### YAML-231

**X056-LS01** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X056-LS01.yaml)

- **设计与用途。** 正样本质量目标 label smoothing：q → q(1−ε)+ε/nc（ε=0.1）
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X056 L-LS01 正样本目标平滑[C]

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"xls"` | — |
| `loss_params.smooth_eps` | — | `0.1` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossXLS](../ultralytics/utils/loss_plugins/xb6_loss.py#L44) · `RTDETRDetectionLossXLS(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, smooth_eps=0.1, **kw)` · `_get_loss_class` 由本类实现。

#### YAML-232

**X057-PScale** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X057-PScale.yaml)

- **设计与用途。** 可学习 PE 缩放（标量 init=1 恒等起步）——PE 强度交给优化器
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X057 A-PScale 可学习PE缩放[C]: init1恒等

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_XPScale", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X057-PScale.yaml#L46) |

**实现入口与构造签名**

- [AIFI_XPScale](../ultralytics/nn/extra_modules/aifi_xinit.py#L15) · `AIFI_XPScale(c1, cm=1024, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-233

**X058-QKV05** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X058-QKV05.yaml)

- **设计与用途。** qkv 投影权重半幅初始化（注意力 logits 幅度起点减半，软启动）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X058 A-QKV05 qkv半幅init[C]: 软启动

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_XQKV05", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X058-QKV05.yaml#L46) |

**实现入口与构造签名**

- [AIFI_XQKV05](../ultralytics/nn/extra_modules/aifi_xinit.py#L46) · `AIFI_XQKV05(c1, cm=1024, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False, qkv_gain=0.5)` · `forward` 由本类实现。

#### YAML-234

**X059-ND300** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X059-ND300.yaml)

- **设计与用途。** 去噪组数 nd 100→300（对照 X003 ND200 的再扩端）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X059 D-ND300 去噪300[C:极端]

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderXND300", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X059-ND300.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoderXND300](../ultralytics/nn/extra_modules/decoder_xcfg.py#L56) · `RTDETRDecoderXND300(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=300, **kw)`

#### YAML-235

**X060-BS-NQ600** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X060-BS-NQ600.yaml)

- **设计与用途。** 冠军 AIFI + 查询扩容 600（X002 的 BS 版）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X060 组合: 冠军BlockSparse+nq600[C]
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors. / https://github.com/ultralytics/yolov5/blob/0c8de3fca4a702f8ff5c435e67f378d1fce70243/models/tf.py#L307-L309 / See this PR for details: https://github.com/ultralytics/ultralytics/pull/1695

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X060-BS-NQ600.yaml#L45) |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 600, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X060-BS-NQ600.yaml#L70) |

**实现入口与构造签名**

- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。
- [RTDETRDecoder](../ultralytics/nn/modules/head.py#L172) · `RTDETRDecoder(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=100, label_noise_ratio=0.5, box_noise_scale=1.0, learnt_init_query=False)` · `forward`, `_get_decoder_input`, `_reset_parameters` 由本类实现。

#### YAML-236

**X061-DoRA1** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X061-DoRA1.yaml)

- **设计与用途。** DoRA 幅向解耦加在 fc1（升维层）（X032 是 fc2，第二落点；[A] DoRA ICML24）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X061 A-DoRA1 fc1幅向解耦[A:DoRA]: 恒等init
- **源码中的文献线索。** 仅供消融对照, 不建议作为论文主创新)

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_XDoRA1", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X061-DoRA1.yaml#L46) |

**实现入口与构造签名**

- [AIFI_XDoRA1](../ultralytics/nn/extra_modules/aifi_xdeep.py#L30) · `AIFI_XDoRA1(c1, cm=1024, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-237

**X062-EncDoRA** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X062-EncDoRA.yaml)

- **设计与用途。** DoRA 加在 encoder score head（第三落点；[A] DoRA ICML24）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X062 D-EncDoRA encoder分数头幅向解耦[A:DoRA第三落点]

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderXEncDoRA", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X062-EncDoRA.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoderXEncDoRA](../ultralytics/nn/extra_modules/decoder_xdeep.py#L13) · `RTDETRDecoderXEncDoRA(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=100, **kw)`

#### YAML-238

**X063-QClamp** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X063-QClamp.yaml)

- **设计与用途。** 质量目标上界 clamp（q_max=0.9）——防分类过自信（val/cls 回升对策）
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X063 L-QClamp 质量目标上界0.9[C: 防过自信]

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"xqclamp"` | — |
| `loss_params.q_max` | — | `0.9` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossXQClamp](../ultralytics/utils/loss_plugins/xdeep_loss.py#L15) · `RTDETRDetectionLossXQClamp(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, q_max=0.9, **kw)` · `_get_loss_class` 由本类实现。

#### YAML-239

**X064-AttnLN** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X064-AttnLN.yaml)

- **设计与用途。** 注意力输出后加额外 LayerNorm 再进残差（双 norm 探针）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X064 A-AttnLN 注意力输出额外LN[C]
- **源码中的文献线索。** 仅供消融对照, 不建议作为论文主创新)

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_XAttnLN", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X064-AttnLN.yaml#L46) |

**实现入口与构造签名**

- [AIFI_XAttnLN](../ultralytics/nn/extra_modules/aifi_xdeep.py#L42) · `AIFI_XAttnLN(c1, cm=1024, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-240

**X065-QScale** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X065-QScale.yaml)

- **设计与用途。** 查询内容逐层可学习缩放（init=1 恒等）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X065 D-QScale 查询逐层缩放[C]: init1恒等

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderXQScale", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X065-QScale.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoderXQScale](../ultralytics/nn/extra_modules/decoder_xdeep.py#L24) · `RTDETRDecoderXQScale(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=100, **kw)` · `_get_decoder_input` 由本类实现。

#### YAML-241

**X066-BS-LIQ** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X066-BS-LIQ.yaml)

- **设计与用途。** 冠军框架 + 可学习初始 query（两文件正文相同、仅行内注释不同——重复配置，见 12.3）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X066 组合: BlockSparse+可学习初始query[C]
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X066-BS-LIQ.yaml#L45) |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderXLIQ", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X066-BS-LIQ.yaml#L70) |

**实现入口与构造签名**

- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。
- [RTDETRDecoderXLIQ](../ultralytics/nn/extra_modules/decoder_xcfg.py#L11) · `RTDETRDecoderXLIQ(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=100, **kw)`

#### YAML-242

**X067-QID-ND200** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X067-QID-ND200.yaml)

- **设计与用途。** 名义组合 QID+ND200，实现退回 QID 基线（头注释注明"需子类、yaml 改 nd 不可"——组合版坑，见 12.3）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X067 组合: 正交init+nd200(需子类, 用XQID+yaml改nd不可)——改用QID基线

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderXQID", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X067-QID-ND200.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoderXQID](../ultralytics/nn/extra_modules/decoder_xqid.py#L17) · `RTDETRDecoderXQID(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=100, label_noise_ratio=0.5, box_noise_scale=1.0, learnt_init_query=False, ortho_gain=1.0, use_jitter=False)` · `_get_decoder_input` 由本类实现。

#### YAML-243

**X068-SmoothL1** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X068-SmoothL1.yaml)

- **设计与用途。** L1 → SmoothL1（beta=1.0，回归形态微调）
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X068 L-SmoothL1 L1->SmoothL1(beta1)[C]

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"xsl1"` | — |
| `loss_params.beta` | — | `1.0` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossXSL1](../ultralytics/utils/loss_plugins/xdeep_loss.py#L43) · `RTDETRDetectionLossXSL1(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, beta=1.0, **kw)` · `_get_loss_bbox` 由本类实现。

#### YAML-244

**X069-GLUFFN** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X069-GLUFFN.yaml)

- **设计与用途。** FFN 隐层 SiLU 门控（SwiGLU 形态；与创 1 StarFFN 同族，仅供消融对照）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X069 A-GLUFFN FFN SiLU门控[C:SwiGLU形态, 创1同族风险, 消融用]
- **源码中的文献线索。** 仅供消融对照, 不建议作为论文主创新)

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_XGLUFFN", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X069-GLUFFN.yaml#L46) |

**实现入口与构造签名**

- [AIFI_XGLUFFN](../ultralytics/nn/extra_modules/aifi_xdeep.py#L63) · `AIFI_XGLUFFN(c1, cm=1024, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-245

**X070-BS-QID** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X070-BS-QID.yaml)

- **设计与用途。** 冠军框架 + 正交初始化查询
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X070 组合: BlockSparse+查询正交init[C]
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X070-BS-QID.yaml#L45) |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderXQID", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X070-BS-QID.yaml#L70) |

**实现入口与构造签名**

- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。
- [RTDETRDecoderXQID](../ultralytics/nn/extra_modules/decoder_xqid.py#L17) · `RTDETRDecoderXQID(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=100, label_noise_ratio=0.5, box_noise_scale=1.0, learnt_init_query=False, ortho_gain=1.0, use_jitter=False)` · `_get_decoder_input` 由本类实现。

#### YAML-246

**X071-BS-DoRA** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X071-BS-DoRA.yaml)

- **设计与用途。** 冠军框架 + score 头行幅向解耦（X041 的 BS 版；文件名从简，token 实为 DoRAH）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X071 组合: BlockSparse+DoRA检测头[A:DoRA]
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X071-BS-DoRA.yaml#L45) |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderXDoRAH", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X071-BS-DoRA.yaml#L70) |

**实现入口与构造签名**

- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。
- [RTDETRDecoderXDoRAH](../ultralytics/nn/extra_modules/decoder_xmisc.py#L51) · `RTDETRDecoderXDoRAH(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=100, **kw)`

#### YAML-247

**X072-BS-QClamp** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X072-BS-QClamp.yaml)

- **设计与用途。** 上述损失机制在冠军框架上的复验版
- **改动范围。** 模型头或融合、顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X072 组合: BlockSparse+质量clamp[C]
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X072-BS-QClamp.yaml#L50) |

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"xqclamp"` | — |
| `loss_params.q_max` | — | `0.9` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossXQClamp](../ultralytics/utils/loss_plugins/xdeep_loss.py#L15) · `RTDETRDetectionLossXQClamp(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, q_max=0.9, **kw)` · `_get_loss_class` 由本类实现。
- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-248

**X073-BS-SiLU** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X073-BS-SiLU.yaml)

- **设计与用途。** 冠军框架 + SiLU / 逐层 DropPath（X054/X007 的 BS 版）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X073 组合: BlockSparse+解码器SiLU[C]
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X073-BS-SiLU.yaml#L45) |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderXSiLU", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X073-BS-SiLU.yaml#L70) |

**实现入口与构造签名**

- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。
- [RTDETRDecoderXSiLU](../ultralytics/nn/extra_modules/decoder_xcfg.py#L68) · `RTDETRDecoderXSiLU(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=None, nd=100, **kw)`

#### YAML-249

**X074-BS-DP** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X074-BS-DP.yaml)

- **设计与用途。** 冠军框架 + SiLU / 逐层 DropPath（X054/X007 的 BS 版）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X074 组合: BlockSparse+解码器DropPath[C]
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X074-BS-DP.yaml#L45) |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderXDP", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X074-BS-DP.yaml#L70) |

**实现入口与构造签名**

- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。
- [RTDETRDecoderXDP](../ultralytics/nn/extra_modules/decoder_xdp.py#L26) · `RTDETRDecoderXDP(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=100, label_noise_ratio=0.5, box_noise_scale=1.0, learnt_init_query=False, dp_max=0.1)`

#### YAML-250

**X075-FCWCAS** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X075-FCWCAS.yaml)

- **设计与用途。** 类频加权 + 分类晚期退火联合插件（单插件承载 X004+X008 双机制；weights 全 1 + floor 0.5, t0=150, t1=300）
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X075 L-FCWCAS 类频+退火联合[C]

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"xfcwcas"` | — |
| `loss_params.weights` | — | `[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]` | — |
| `loss_params.t0_ep` | — | `150` | — |
| `loss_params.t1_ep` | — | `300` | — |
| `loss_params.floor` | — | `0.5` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossXFCWCAS](../ultralytics/utils/loss_plugins/xb8_loss.py#L15) · `RTDETRDetectionLossXFCWCAS(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, weights=None, t0_ep=150, t1_ep=300, floor=0.5, ipe=1618, **kw)` · `forward`, `_get_loss_class` 由本类实现。

#### YAML-251

**X076-HeadTemp** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X076-HeadTemp.yaml)

- **设计与用途。** 逐头可学习温度 tau_h（logits/tau_h，init=1 恒等；+8 参数）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X076 A-HeadTemp 逐头温度[C]: init1恒等+8

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_XHeadTemp", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X076-HeadTemp.yaml#L46) |

**实现入口与构造签名**

- [AIFI_XHeadTemp](../ultralytics/nn/extra_modules/aifi_xbatch8.py#L51) · `AIFI_XHeadTemp(c1, cm=1024, num_heads=8)` · `forward` 由本类实现。

#### YAML-252

**X077-CrossScale** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X077-CrossScale.yaml)

- **设计与用途。** 交叉注意力输出逐层可学习缩放（init=1 恒等）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X077 D-CrossScale 交叉注意力缩放[C]: init1恒等

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderXCrossScale", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X077-CrossScale.yaml#L70) |

**实现入口与构造签名**

- [RTDETRDecoderXCrossScale](../ultralytics/nn/extra_modules/decoder_xbatch8.py#L28) · `RTDETRDecoderXCrossScale(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=100, **kw)`

#### YAML-253

**X078-SizeQ** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X078-SizeQ.yaml)

- **设计与用途。** 小目标质量目标提升：q ×= 1+beta·lam(s)（capped；beta=0.3, tau=1/32，与 DSAW 同款尺度门）
- **改动范围。** 顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X078 L-SizeQ 小目标质量目标提升[C]

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"xsizeq"` | — |
| `loss_params.beta` | — | `0.3` | — |
| `loss_params.tau` | — | `0.03125` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossXSizeQ](../ultralytics/utils/loss_plugins/xb8_loss.py#L65) · `RTDETRDetectionLossXSizeQ(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, beta=0.3, tau=0.03125, **kw)` · `forward`, `_get_loss`, `_get_loss_class` 由本类实现。

#### YAML-254

**X079-FFNSiLU** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X079-FFNSiLU.yaml)

- **设计与用途。** FFN 激活 GELU→SiLU（与 X054 解码器版互补；0 新参）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X079 A-FFNSiLU FFN激活SiLU[C]

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_XFFNSiLU", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X079-FFNSiLU.yaml#L46) |

**实现入口与构造签名**

- [AIFI_XFFNSiLU](../ultralytics/nn/extra_modules/aifi_xbatch8.py#L65) · `AIFI_XFFNSiLU(c1, cm=1024, num_heads=8)` · `forward` 由本类实现。

#### YAML-255

**X080-BS-NDP8** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X080-BS-NDP8.yaml)

- **设计与用途。** 冠军 AIFI + 采样点 8（X014 的 BS 版）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X080 组合: BlockSparse+交叉注意力采样8[C]
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors. / https://github.com/ultralytics/yolov5/blob/0c8de3fca4a702f8ff5c435e67f378d1fce70243/models/tf.py#L307-L309 / See this PR for details: https://github.com/ultralytics/ultralytics/pull/1695

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X080-BS-NDP8.yaml#L45) |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 8, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X080-BS-NDP8.yaml#L70) |

**实现入口与构造签名**

- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。
- [RTDETRDecoder](../ultralytics/nn/modules/head.py#L172) · `RTDETRDecoder(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=100, label_noise_ratio=0.5, box_noise_scale=1.0, learnt_init_query=False)` · `forward`, `_get_decoder_input`, `_reset_parameters` 由本类实现。

#### YAML-256

**X081-BS-FCW** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X081-BS-FCW.yaml)

- **设计与用途。** 上述损失机制在冠军框架上的复验版
- **改动范围。** 模型头或融合、顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X081 冠军+类频校准[A:FRACAL]
- **源码中的文献线索。** 灵感: Fractal Calibration for Long-Tailed Object Detection (FRACAL), / CVPR 2025 (Alexandridis et al.; CVPR poster 33914 / OpenReview / CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X081-BS-FCW.yaml#L50) |

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"xfcw"` | — |
| `loss_params.weights` | — | `[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossXFCW](../ultralytics/utils/loss_plugins/xfcw_loss.py#L19) · `RTDETRDetectionLossXFCW(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, weights=None, **kw)` · `_get_loss_class` 由本类实现。
- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-257

**X082-BS-CAS** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X082-BS-CAS.yaml)

- **设计与用途。** 上述损失机制在冠军框架上的复验版
- **改动范围。** 模型头或融合、顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X082 冠军+分类晚期退火[C]
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X082-BS-CAS.yaml#L53) |

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"xcas"` | — |
| `loss_params.t0_ep` | — | `150` | — |
| `loss_params.t1_ep` | — | `300` | — |
| `loss_params.floor` | — | `0.5` | — |
| `loss_params.ipe` | — | `1618` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossXCAS](../ultralytics/utils/loss_plugins/xcas_loss.py#L14) · `RTDETRDetectionLossXCAS(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, t0_ep=150, t1_ep=300, floor=0.5, ipe=1618, **kw)` · `forward` 由本类实现。
- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-258

**X083-BS-SizeQ** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X083-BS-SizeQ.yaml)

- **设计与用途。** 上述损失机制在冠军框架上的复验版
- **改动范围。** 模型头或融合、顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X083 冠军+小目标质量提升[C]
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X083-BS-SizeQ.yaml#L51) |

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"xsizeq"` | — |
| `loss_params.beta` | — | `0.3` | — |
| `loss_params.tau` | — | `0.03125` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossXSizeQ](../ultralytics/utils/loss_plugins/xb8_loss.py#L65) · `RTDETRDetectionLossXSizeQ(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, beta=0.3, tau=0.03125, **kw)` · `forward`, `_get_loss`, `_get_loss_class` 由本类实现。
- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-259

**X084-BS-NegG** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X084-BS-NegG.yaml)

- **设计与用途。** 上述损失机制在冠军框架上的复验版
- **改动范围。** 模型头或融合、顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X084 冠军+负样本gamma3[C]
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X084-BS-NegG.yaml#L50) |

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"xnegg"` | — |
| `loss_params.neg_gamma` | — | `3.0` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossXNegG](../ultralytics/utils/loss_plugins/xb6_loss.py#L14) · `RTDETRDetectionLossXNegG(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, alpha=0.75, neg_gamma=3.0, **kw)` · `_get_loss_class` 由本类实现。
- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-260

**X085-BS-LS** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X085-BS-LS.yaml)

- **设计与用途。** 上述损失机制在冠军框架上的复验版
- **改动范围。** 模型头或融合、顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X085 冠军+目标平滑[C]
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X085-BS-LS.yaml#L50) |

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"xls"` | — |
| `loss_params.smooth_eps` | — | `0.1` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossXLS](../ultralytics/utils/loss_plugins/xb6_loss.py#L44) · `RTDETRDetectionLossXLS(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, smooth_eps=0.1, **kw)` · `_get_loss_class` 由本类实现。
- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-261

**X086-BS-SL1** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X086-BS-SL1.yaml)

- **设计与用途。** 上述损失机制在冠军框架上的复验版
- **改动范围。** 模型头或融合、顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X086 冠军+SmoothL1[C]
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X086-BS-SL1.yaml#L50) |

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"xsl1"` | — |
| `loss_params.beta` | — | `1.0` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossXSL1](../ultralytics/utils/loss_plugins/xdeep_loss.py#L43) · `RTDETRDetectionLossXSL1(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, beta=1.0, **kw)` · `_get_loss_bbox` 由本类实现。
- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-262

**X087-BS-CLS15** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X087-BS-CLS15.yaml)

- **设计与用途。** cls_gain 1→1.5 / giou_gain 2→1.5（X037/X038 的 BS 版）
- **改动范围。** 模型头或融合、顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X087 冠军+cls增益1.5[C]
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X087-BS-CLS15.yaml#L50) |

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"xgain"` | — |
| `loss_params.cls_gain` | — | `1.5` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossXGain](../ultralytics/utils/loss_plugins/xgain_loss.py#L10) · 仅定位到类声明，当前源码无法通过 Python 静态语法解析。
- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-263

**X088-BS-GIOU15** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X088-BS-GIOU15.yaml)

- **设计与用途。** cls_gain 1→1.5 / giou_gain 2→1.5（X037/X038 的 BS 版）
- **改动范围。** 模型头或融合、顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X088 冠军+giou减权[C]
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X088-BS-GIOU15.yaml#L50) |

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"xgain"` | — |
| `loss_params.giou_gain` | — | `1.5` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossXGain](../ultralytics/utils/loss_plugins/xgain_loss.py#L10) · 仅定位到类声明，当前源码无法通过 Python 静态语法解析。
- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-264

**X089-BS-DNw** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X089-BS-DNw.yaml)

- **设计与用途。** DN 损失权重 ×0.5（X047 的 BS 版）
- **改动范围。** 模型头或融合、顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X089 冠军+DN减权[C]
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X089-BS-DNw.yaml#L50) |

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"xdnw"` | — |
| `loss_params.dn_weight` | — | `0.5` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossXDNW](../ultralytics/utils/loss_plugins/xdnw_loss.py#L10) · `RTDETRDetectionLossXDNW(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, dn_weight=0.5, **kw)` · `forward` 由本类实现。
- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-265

**X090-BS-QScale** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X090-BS-QScale.yaml)

- **设计与用途。** 冠军框架 + 查询内容缩放（X065 的 BS 版）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X090 冠军+查询缩放[C]
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X090-BS-QScale.yaml#L45) |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderXQScale", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X090-BS-QScale.yaml#L70) |

**实现入口与构造签名**

- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。
- [RTDETRDecoderXQScale](../ultralytics/nn/extra_modules/decoder_xdeep.py#L24) · `RTDETRDecoderXQScale(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=100, **kw)` · `_get_decoder_input` 由本类实现。

#### YAML-266

**X092-BS-ND200** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X092-BS-ND200.yaml)

- **设计与用途。** 冠军 AIFI + 去噪 200 组（X003 的 BS 版）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X092 冠军+去噪200[C]
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X092-BS-ND200.yaml#L45) |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderXND200", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X092-BS-ND200.yaml#L70) |

**实现入口与构造签名**

- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。
- [RTDETRDecoderXND200](../ultralytics/nn/extra_modules/decoder_xqid.py#L48) · `RTDETRDecoderXND200(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=200, **kw)`

#### YAML-267

**X093-BS-BN15** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X093-BS-BN15.yaml)

- **设计与用途。** 冠军 AIFI + box 1.5/label 0.7 噪声（X017 的 BS 版）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X093 冠军+噪声增强[C]
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X093-BS-BN15.yaml#L45) |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderXBN15", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X093-BS-BN15.yaml#L70) |

**实现入口与构造签名**

- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。
- [RTDETRDecoderXBN15](../ultralytics/nn/extra_modules/decoder_xcfg.py#L22) · `RTDETRDecoderXBN15(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=100, **kw)`

#### YAML-268

**X094-BS-NDL4** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X094-BS-NDL4.yaml)

- **设计与用途。** 冠军 AIFI + 解码器 4 层（X015 的 BS 版）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X094 冠军+解码器4层[C]
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors. / https://github.com/ultralytics/yolov5/blob/0c8de3fca4a702f8ff5c435e67f378d1fce70243/models/tf.py#L307-L309 / See this PR for details: https://github.com/ultralytics/ultralytics/pull/1695

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X094-BS-NDL4.yaml#L45) |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 4]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X094-BS-NDL4.yaml#L70) |

**实现入口与构造签名**

- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。
- [RTDETRDecoder](../ultralytics/nn/modules/head.py#L172) · `RTDETRDecoder(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=100, label_noise_ratio=0.5, box_noise_scale=1.0, learnt_init_query=False)` · `forward`, `_get_decoder_input`, `_reset_parameters` 由本类实现。

#### YAML-269

**X095-BS-CM1280** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X095-BS-CM1280.yaml)

- **设计与用途。** BlockSparse cm 1024→1280（容量端；对照 X019）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X095 冠军+FFN 1280[C]
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1280, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X095-BS-CM1280.yaml#L46) |

**实现入口与构造签名**

- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-270

**X096-BS-LIQ** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X096-BS-LIQ.yaml)

- **设计与用途。** 冠军框架 + 可学习初始 query（两文件正文相同、仅行内注释不同——重复配置，见 12.3）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X096 冠军+可学习初始query[C]
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X096-BS-LIQ.yaml#L45) |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderXLIQ", ["nc", 256, 300, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X096-BS-LIQ.yaml#L70) |

**实现入口与构造签名**

- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。
- [RTDETRDecoderXLIQ](../ultralytics/nn/extra_modules/decoder_xcfg.py#L11) · `RTDETRDecoderXLIQ(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=100, **kw)`

#### YAML-271

**X097-BS-EvIdx2** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X097-BS-EvIdx2.yaml)

- **设计与用途。** 冠军 AIFI + 倒数第 2 层输出评估（X009 的 BS 版）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X097 冠军+eval_idx=-2[C]
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors. / https://github.com/ultralytics/yolov5/blob/0c8de3fca4a702f8ff5c435e67f378d1fce70243/models/tf.py#L307-L309 / See this PR for details: https://github.com/ultralytics/ultralytics/pull/1695

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X097-BS-EvIdx2.yaml#L45) |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3, 1024, -2]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X097-BS-EvIdx2.yaml#L70) |

**实现入口与构造签名**

- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。
- [RTDETRDecoder](../ultralytics/nn/modules/head.py#L172) · `RTDETRDecoder(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=100, label_noise_ratio=0.5, box_noise_scale=1.0, learnt_init_query=False)` · `forward`, `_get_decoder_input`, `_reset_parameters` 由本类实现。

#### YAML-272

**X098-BS-NQ600ND200** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X098-BS-NQ600ND200.yaml)

- **设计与用途。** 双赢家叠加（X002+X003 的 BS 版组合）
- **改动范围。** 模型头或融合。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X098 冠军+nq600+nd200[C]
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X098-BS-NQ600ND200.yaml#L45) |
| L24 `[[17, 20, 23], 1, "RTDETRDecoder", ["nc", 256, 300, 4, 8, 3]]` | L24 `[[17, 20, 23], 1, "RTDETRDecoderXND200", ["nc", 256, 600, 4, 8, 3]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X098-BS-NQ600ND200.yaml#L70) |

**实现入口与构造签名**

- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。
- [RTDETRDecoderXND200](../ultralytics/nn/extra_modules/decoder_xqid.py#L48) · `RTDETRDecoderXND200(nc=80, ch=(512, 1024, 2048), hd=256, nq=300, ndp=4, nh=8, ndl=6, d_ffn=1024, eval_idx=-1, dropout=0.0, act=nn.ReLU(), nd=200, **kw)`

#### YAML-273

**X099-BS-XGBR** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X099-BS-XGBR.yaml)

- **设计与用途。** giou_gain 2→3 / bbox_gain 5→6（X018/X028 的 BS 版）
- **改动范围。** 模型头或融合、顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X099 冠军+giou增益3[C]
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X099-BS-XGBR.yaml#L50) |

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"xgbr"` | — |
| `loss_params.giou_gain` | — | `3.0` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossXGBR](../ultralytics/utils/loss_plugins/xgbr_loss.py#L10) · `RTDETRDetectionLossXGBR(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, giou_gain=3.0, **kw)`
- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。

#### YAML-274

**X100-BS-XBBR** · [完整 YAML](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X100-BS-XBBR.yaml)

- **设计与用途。** giou_gain 2→3 / bbox_gain 5→6（X018/X028 的 BS 版）
- **改动范围。** 模型头或融合、顶层训练或模型选项。实际 YAML 声明 backbone 9 层、head 16 层。
- **YAML 补充说明。** X100 冠军+bbox增益6[C]
- **源码中的文献线索。** CVPR 2026. https://github.com/brianwang00001/sparse-vggt / Block routing is based on mean-pooled query/key block descriptors.

**模型头与融合层声明**

| B 的层 | 当前 YAML 的层 |
| --- | --- |
| L10 `[-1, 1, "AIFI", [1024, 8]]` | L10 `[-1, 1, "AIFI_BlockSparse", [1024, 8]]` [YAML 行](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-X100-BS-XBBR.yaml#L50) |

**顶层配置**

| 键 | B | 当前 YAML | 参数说明 |
| --- | --- | --- | --- |
| `loss_name` | — | `"xbbr"` | — |
| `loss_params.bbox_gain` | — | `6.0` | — |

**实现入口与构造签名**

- [RTDETRDetectionLossXBBR](../ultralytics/utils/loss_plugins/xmisc_loss.py#L15) · `RTDETRDetectionLossXBBR(nc=80, loss_gain=None, aux_loss=True, use_fl=True, use_vfl=False, bbox_gain=6.0, **kw)`
- [AIFI_BlockSparse](../ultralytics/nn/extra_modules/aifi_block_sparse.py#L90) · `AIFI_BlockSparse(c1, cm=2048, num_heads=8, block_size=4, topk=4, dropout=0.0, act=nn.GELU(), normalize_before=False)` · `forward` 由本类实现。


### X 系列旧方案登记的论文线索

这些是登记时的线索。相关机制见第 2 节和配置详情。旧 [A] 表示原登记已核，[B] 表示候选或待核。

| 编号 | 旧登记 |
| --- | --- |
| X004 | [A]FRACAL CVPR2025 |
| X005 | [B]待核实 |
| X010 | [A]LogN IJCV2024 |
| X031 | [B]ECCV24候选 |
| X032 | [A]DoRA ICML24 Oral |
| X041 | [A]DoRA ICML24 |
