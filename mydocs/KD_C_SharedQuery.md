# 方案 C｜基于共享参考框与区域关系的 RT-DETR 蒸馏

**研究问题**　教师和学生独立选择的 Top-K 查询通常不对应同一对象。若只共享空间参考框，让各自的解码器独立读取图像，并同时迁移前景区域间的关系，能否在不改动学生推理结构的条件下提高密集场景召回与定位精度？

默认教师为本仓库训练的 RT-DETR-R50，学生为原始 FSV7。教师与学生都使用 640×640 视图。**当前工作区没有默认 R50 教师权重**，需要先准备十类 VisDrone 教师。本文中的增益系数是实验起点，未取得方案 C 的训练成绩。

**当前验证范围**　已用随机初始化的原生十类 R50 对一张 82 个 GT 的真实训练图生成 192 个辅助查询与两层 64×64 关系矩阵，并通过缓存校验。学生侧用合成监督验证了 FSV7 的前向、反向和纯学生导出。另两条路线见[方案 A](KD_A_Dome.md)和[方案 B](KD_B_FSV7.md)。

## 1　实现范围与已有研究

- [KD-DETR，CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Wang_KD-DETR_Knowledge_Distillation_for_Detection_Transformer_with_Consistent_Distillation_Points_CVPR_2024_paper.pdf)（[代码](https://github.com/wennyuhey/KD-DETR)）提出一致蒸馏点。[CLoCKDistill，WACV 2026](https://openaccess.thecvf.com/content/WACV2026/papers/Lan_CLoCKDistill_Consistent_Location_and_Context_aware_Knowledge_Distillation_for_DETRs_WACV_2026_paper.pdf)（[代码](https://github.com/lanqz7766/CLoCKDistill)）研究位置感知的编码器信息与 GT 引导查询。
- 本仓库采用共享 GT 框和确定性位置扰动、各模型自身的查询内容、独立辅助解码以及 f3/f4 实例关系。这是针对当前 RT-DETR 接口的实验设计，不能称为上述方法的完整复现或宣称首次提出共享查询。
- 默认 [R50 配置](../ultralytics/cfg/models/rt-detr/rtdetr-r50.yaml) 用第 19/22/25 层与 6 层解码器。[学生配置](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml) 用第 17/20/23 层与 3 层解码器。两者头部输入按 f3/f4/f5 排列，允许不同层数和隐藏维度。
- 教师需具备本地 RT-DETR 的 `input_proj`、`enc_output`、`decoder` 及预测头接口。官方 D-FINE 原生权重、通用 COCO 分类头和普通 Top-K 结果不能直接用作当前 C 缓存。若将来适配 D-FINE，须对同一组参考框运行专用辅助解码并做类型和通道顺序校验。

## 2　训练流程与损失

实现在 [shared_query.py](../ultralytics/models/rtdetr/kd/shared_query.py)。教师离线生成监督，训练时学生只加载当前视图的缓存。

1. **共享坐标。** 用归一化 `cx, cy, w, h` 框，按 y、x、宽、高稳定排序。单图超过 `max_gt=64` 个 GT 时沿排序均匀抽样。每个入选框产生原框、中心向左上和右下分别移动 0.25 倍宽高的两框，位移受图像边界限制。默认每图至多 192 个辅助查询。`jitter=0` 只使用原框。该上限不裁减原检测损失的 GT 或普通查询。
2. **独立解码。** 在常规前向中临时捕获检测头输入投影，避免重复更新 BN。取本模型 f3 投影在各共享中心的双线性采样值，经 `enc_output` 得到查询内容。将参考框逆 sigmoid 后单独调用解码器，读取各自最终层的框和十类原始 logits。教师和学生通过相同参考点顺序配对。辅助查询与普通 300 个查询、DN 查询没有自注意力连接，类别标签不作为内容输入。
3. **响应筛选。** 教师辅助框的最高分类型须与该参考框所属 GT 一致，且与原 GT 的 IoU 至少 0.5。通过筛选的查询按该 IoU 归一化加权。对十类独立 sigmoid 响应，分类项为温度 T=2 的逐类 Bernoulli KL 均值乘 T²。定位项为师生框之间的 5 倍 L1 坐标误差和加 2 倍 (1−GIoU)。若没有可靠响应，这两项为零。
4. **区域关系。** 在各自 f3/f4 投影的每个入选原 GT 内均匀采样 3×3 个子区域中心，均值池化并对通道向量做 L2 归一化。对每个尺度计算同图不同 GT 之间的余弦相似度矩阵，取师生矩阵非对角元素的均方误差，再平均两个尺度。该项以真实前景区域为锚，独立于辅助响应门槛。少于两个 GT 时为零。

联合损失在保留原始 VFL、框回归、逐层匈牙利匹配、辅助项和 DN 的基础上增加三项。

> L = L_det + ρ(t) · (0.25 L_query_cls + 0.25 L_query_box + 0.50 L_region)

默认前 15% 进度线性升权，最后 20% 退火。两个响应项的有效数分别统计通过筛选的查询数，关系项统计无向 GT 对数 M(M−1)/2。辅助响应以 GT 为起点，可能仅学习微小修正。建议同步检查移除辅助分支后的 E00 与 E11，评估知识能否迁移至学生自行选择的查询。

## 3　准备教师与缓存

所有命令均从项目根目录执行，用当前项目的 Python 环境。先查 [c_r50.yaml](../ultralytics/cfg/kd/c_r50.yaml) 的 `teacher.weights`、`init` 与 `dataset/data.yaml`。如果已有兼容教师，可直接修改权重路径并跳过训练教师的命令。仅加载来源可信的本地权重。

如需训练教师，可用本地 `train.py`。该脚本当前默认 350 轮、batch 4、640 输入及 pretrained=False。它按数据集覆盖模型 YAML 的类别数。此命令是一次单独的正式训练，需要相应显存与时间。

~~~powershell
python train.py --model ultralytics/cfg/models/rt-detr/rtdetr-r50.yaml --name rtdetr-r50-visdrone --device 0
python val.py runs/train/rtdetr-r50-visdrone/weights/best.pt --data dataset/data.yaml --split val
~~~

若运行目录自动增加后缀，按实际目录更新配置。核对教师的十个类别顺序、权重来源、只在 train 更新参数和验证图像数量。建议先比较教师、原生 300 查询学生和 QEPF 学生的 AP、AP75、小目标与密集组同类 R75。大骨干并不保证在 VisDrone 上更强。若教师在目标分组持续不占优，先更换教师或只保留对照价值。

先用两图检查缓存流程，再补齐整个 train 的视图并运行完整检查。

~~~powershell
python tools/kd/cache_teacher.py --config ultralytics/cfg/kd/c_r50.yaml --device cuda:0 --limit 2
python tools/kd/cache_teacher.py --config ultralytics/cfg/kd/c_r50.yaml --device cuda:0
python train_kd.py --config ultralytics/cfg/kd/c_r50.yaml --device 0 --check
~~~

默认目录是 `runs/kd-cache/c_r50`。`--limit 2` 的产物不能代替全量缓存。每个样本需使用对应的原图或水平翻转视图，外加随机裁剪、仿射、颜色增强会破坏缓存一致性。替换教师、输入尺寸、`max_gt` 或 `jitter` 时请改用新目录重建。温度、可靠性阈值与损失系数仅影响训练。

|缓存字段|单图形状|含义|
|---|---|---|
|`shared_refs`|Q × 4|按约定顺序排列的共享参考框，训练时复算校验|
|`shared_logits`|Q × 10|教师辅助解码的原始十类 logits|
|`shared_boxes`|Q × 4|教师辅助解码的归一化预测框|
|`shared_relations`|2 × M × M|两层 GT 区域相似度|

默认上限时四组 FP32 数值约 45.5 KiB/视图，另计元数据和文件开销。离线缓存不需双网同时驻留显存。学生仍需保留每图辅助解码的反向图，密集图上的原始 DN 数量也会影响峰值。优先测试最密图，资源不足时可降低 `max_gt` 并重建缓存，或调小所有配对实验的 batch。

## 4　运行、评价与消融

无 KD 对照可先独立检查，无需教师缓存。以下对照和 KD 使用同一学生初始化、相同视图、批量与训练预算。

~~~powershell
python train_kd.py --config ultralytics/cfg/kd/c_r50.yaml --device 0 --no-kd --check
python train_kd.py --config ultralytics/cfg/kd/c_r50.yaml --device 0 --no-kd --name kd-c-control
python train_kd.py --config ultralytics/cfg/kd/c_r50.yaml --device 0 --name kd-c
~~~

默认用原始 FSV7 best.pt 微调 40 轮。若从头复验，对照与实验均加 `--scratch`，用不同实验名，显式设置配对的训练轮次和学习率。以实际运行目录中的 `weights/best-student.pt` 或 `weights/last-student.pt` 作为纯学生文件，比较组保持相同选权规则。

~~~powershell
python tools/kd/eval_matrix.py --config ultralytics/cfg/kd/c_r50.yaml --weights runs/train/kd-c-control/weights/last-student.pt --device 0 --batch 4 --output runs/kd-eval/c_control.json
python tools/kd/eval_matrix.py --config ultralytics/cfg/kd/c_r50.yaml --weights runs/train/kd-c/weights/last-student.pt --device 0 --batch 4 --output runs/kd-eval/c_kd.json
~~~

[四出口工具](../tools/kd/eval_matrix.py) 要求每次使用新的 JSON 路径。E00/E01 原生 300 查询，E10/E11 扩至 780 再按 D3 取 300。E00/E10 使用 D3 概率，E01/E11 使用 0.6×D2 + 0.4×D3 概率，框均来自 D3。`cases` 指标为 0–1 小数，`delta_pp` 为同一权重的出口差值。蒸馏收益应取两个文件中相同出口的 AP 差乘 100，主看 E11，并另报 E00。

推荐按 `gains` 依次测仅响应、仅关系、两者合用、仅分类与仅定位，再测 `jitter=0`、`min_iou=0.4/0.5/0.6`、`max_gt=32/64/128`。每个比较使用相同种子与数据顺序，并记录有效查询数、关系对数、步时与显存。若只改善辅助分支损失，部署 AP 或密集双目标召回没有提升，不应据此宣称蒸馏有效。

以下 CPU 单测只在本地保留，运行时无需教师权重或数据集。克隆仓库后可跳过这一步。

~~~powershell
python -B -m unittest discover -s tests -p test_kd_shared_query.py -v
~~~
