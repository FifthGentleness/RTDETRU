# RT-DETR 知识蒸馏（KD）

本目录收录方案 A 至 D 的配置和使用说明。方案 D 另附[权重选择与梯度复核](KD_D_FSV7.md#权重选择与梯度复核)。文档中的命令均从 RTDETRU 仓库根目录运行。

## 1. 训练入口与辅助工具

常用顺序是先生成教师缓存，再训练学生，最后评估导出的学生权重。使用 `--no-kd` 训练对照组时可跳过缓存步骤。

| 文件 | 适用方案 | 作用 |
|---|---|---|
| [`tools/kd/cache_teacher.py`](../../tools/kd/cache_teacher.py) | A、B、C、D | 对训练图及其水平翻转视图提取教师知识，保存为 `.npz`，供学生训练时读取。 |
| [`train_kd.py`](../../train_kd.py) | A、B、C、D | 统一训练入口，支持选择方案、训练前检查、无蒸馏对照、随机初始化和断点续训。 |
| [`tools/kd/eval_matrix.py`](../../tools/kd/eval_matrix.py) | A、B、C、D | 对同一份权重交叉比较查询数量和 D2/D3 分类融合开关，输出四组指标及差值。 |

## 2. 方案配置与说明文档

配置文件位于 `ultralytics/cfg/kd/`，文档位于 `mydocs/kd/`。调整教师路径、训练参数或损失权重时，先查看对应的 YAML。

| 方案 | 文件 | 作用 |
|---|---|---|
| A | [`a_dome.yaml`](../../ultralytics/cfg/kd/a_dome.yaml) | 指定 Dome-DETR-M 教师、类别映射、近邻范围及归属、边界和分类损失权重。 |
| A | [`KD_A_Dome.md`](KD_A_Dome.md) | 说明如何准备外部教师、生成缓存和评估学生模型，以及相邻小目标的实例区分和边界消融实验。 |
| B | [`b_fsv7.yaml`](../../ultralytics/cfg/kd/b_fsv7.yaml) | 设置 960 教师与 640 学生的输入尺寸、局部采样网格和定位优势阈值。 |
| B | [`KD_B_FSV7.md`](KD_B_FSV7.md) | 说明如何用本地 FSV7 权重开展跨分辨率自蒸馏，并比较特征、分类与定位监督的作用。 |
| C | [`c_r50.yaml`](../../ultralytics/cfg/kd/c_r50.yaml) | 指定 RT-DETR-R50 教师、每图采样目标上限、参考框扰动幅度和各项损失权重。 |
| C | [`KD_C_SharedQuery.md`](KD_C_SharedQuery.md) | 说明如何准备 R50 教师、构造共享查询、独立解码及评估区域关系蒸馏。 |
| D | [`d_fsv7.yaml`](../../ultralytics/cfg/kd/d_fsv7.yaml) | 指定 BlockSparse 教师、FSV7 学生、教师缓存及四项损失系数。 |
| D | [`KD_D_FSV7.md`](KD_D_FSV7.md) | 说明特征与分量蒸馏的损失设计、四组实验命令、权重依据及评估方法。 |

## 3. 蒸馏核心模块

以下文件均位于 `ultralytics/models/rtdetr/kd/`。修改蒸馏算法时，方案 A 主要看 `neighbor.py`，方案 B 看 `spatial.py`，方案 C 看 `shared_query.py`，方案 D 看 `area.py`、`contrast.py` 和 `component.py`。

| 文件 | 适用方案 | 作用 |
|---|---|---|
| [`__init__.py`](../../ultralytics/models/rtdetr/kd/__init__.py) | 通用 | 将目录标记为 Python 包，避免加载外部教师时提前导入学生模型依赖。 |
| [`config.py`](../../ultralytics/models/rtdetr/kd/config.py) | 通用 | 读取并校验 YAML，计算文件哈希和随训练进度变化的蒸馏系数。 |
| [`cache.py`](../../ultralytics/models/rtdetr/kd/cache.py) | 通用 | 读取图像与标注、同步翻转、读写缓存，检查教师、图像、标注和张量是否匹配。 |
| [`student.py`](../../ultralytics/models/rtdetr/kd/student.py) | 通用 | 提取学生训练特征和预测，将蒸馏损失加入原检测损失，并构建可独立部署的纯学生模型。 |
| [`trainer.py`](../../ultralytics/models/rtdetr/kd/trainer.py) | 通用 | 将训练视图与对应缓存配对，调节蒸馏强度、记录指标、校验断点并导出学生权重。 |
| [`alignment.py`](../../ultralytics/models/rtdetr/kd/alignment.py) | A、B、D | 按同一真实目标对齐师生各自匹配到的查询，标记未匹配目标，避免直接按查询序号配对。 |
| [`dome.py`](../../ultralytics/models/rtdetr/kd/dome.py) | A | 加载并冻结 Dome 教师，映射十类标签、剔除填充查询，提取细尺度特征和预测。 |
| [`neighbor.py`](../../ultralytics/models/rtdetr/kd/neighbor.py) | A | 筛选相邻目标对，计算局部点的实例归属、两框相向边界间隔及可选分类关系损失。 |
| [`spatial.py`](../../ultralytics/models/rtdetr/kd/spatial.py) | B | 对齐 P2 和 f3 的局部分布，蒸馏可靠的类别响应，仅在教师定位更准时学习其框。 |
| [`shared_query.py`](../../ultralytics/models/rtdetr/kd/shared_query.py) | C | 根据真实框生成共享参考框，让师生分别解码，并比较查询响应和 f3、f4 区域间的相似度。 |
| [`area.py`](../../ultralytics/models/rtdetr/kd/area.py) | D | 在 P2 特征图上计算目标区域与周边背景的面积监督损失。 |
| [`contrast.py`](../../ultralytics/models/rtdetr/kd/contrast.py) | D | 比较师生在 P2 和 f3 上区分目标与背景的能力，计算方向补偿损失。 |
| [`component.py`](../../ultralytics/models/rtdetr/kd/component.py) | D | 分别筛选有益的分类与定位分量并计算蒸馏损失。 |
| [`small_metrics.py`](../../ultralytics/models/rtdetr/kd/small_metrics.py) | D | 根据验证集标注与预测计算小目标 AP 和 AR。 |
