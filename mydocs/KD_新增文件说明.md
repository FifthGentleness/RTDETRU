# RT-DETR 知识蒸馏新增文件说明

三套方案共新增 **27 个文件**。其中 20 个随仓库提交，包括 1 个训练入口、3 个辅助工具、3 份配置、10 个核心模块和 3 份方案文档。另有 7 个测试文件只保留在本地。本索引另计。

## 1. 训练入口与辅助工具

常用顺序是先生成教师缓存，再训练学生，最后评估导出的学生权重。方案 A 可先评估教师。使用 `--no-kd` 训练对照组时可跳过缓存步骤。

| 文件 | 适用方案 | 作用 |
|---|---|---|
| [`tools/kd/audit_teacher.py`](../tools/kd/audit_teacher.py) | A | 在 VisDrone 验证集上评估 Dome 教师的检测精度、有效查询数和小目标覆盖率。 |
| [`tools/kd/cache_teacher.py`](../tools/kd/cache_teacher.py) | A、B、C | 对训练图及其水平翻转视图提取教师知识，保存为 `.npz`，供学生训练时读取。 |
| [`train_kd.py`](../train_kd.py) | A、B、C | 统一训练入口，支持选择方案、训练前检查、无蒸馏对照、随机初始化和断点续训。 |
| [`tools/kd/eval_matrix.py`](../tools/kd/eval_matrix.py) | A、B、C | 对同一份权重交叉测试查询数量和 D2/D3 分类融合开关，输出四组指标及差值。 |

## 2. 方案配置与说明文档

配置文件位于 `ultralytics/cfg/kd/`，文档位于 `mydocs/`。调整教师路径、训练参数或损失权重时，先查看对应的 YAML。

| 方案 | 文件 | 作用 |
|---|---|---|
| A | [`a_dome.yaml`](../ultralytics/cfg/kd/a_dome.yaml) | 指定 Dome-DETR-M 教师、类别映射、近邻范围及归属、边界和分类损失权重。 |
| A | [`KD_A_Dome.md`](KD_A_Dome.md) | 说明外部教师的准备与评估方法，以及相邻小目标的实例区分和边界消融实验。 |
| B | [`b_fsv7.yaml`](../ultralytics/cfg/kd/b_fsv7.yaml) | 设置 960 教师与 640 学生的输入尺寸、局部采样网格和定位优势阈值。 |
| B | [`KD_B_FSV7.md`](KD_B_FSV7.md) | 说明如何用本地 FSV7 权重开展跨分辨率自蒸馏，并比较特征、分类与定位监督的作用。 |
| C | [`c_r50.yaml`](../ultralytics/cfg/kd/c_r50.yaml) | 指定 RT-DETR-R50 教师、每图采样目标上限、参考框扰动幅度和各项损失权重。 |
| C | [`KD_C_SharedQuery.md`](KD_C_SharedQuery.md) | 说明如何准备 R50 教师、构造共享查询、独立解码及评估区域关系蒸馏。 |

## 3. 蒸馏核心模块

以下文件均位于 `ultralytics/models/rtdetr/kd/`。修改蒸馏算法时，方案 A 主要看 `neighbor.py`，方案 B 看 `spatial.py`，方案 C 看 `shared_query.py`。

| 文件 | 适用方案 | 作用 |
|---|---|---|
| [`__init__.py`](../ultralytics/models/rtdetr/kd/__init__.py) | 通用 | 将目录标记为 Python 包，避免加载外部教师时提前导入学生模型依赖。 |
| [`config.py`](../ultralytics/models/rtdetr/kd/config.py) | 通用 | 读取并校验 YAML，计算文件哈希和随训练进度变化的蒸馏系数。 |
| [`cache.py`](../ultralytics/models/rtdetr/kd/cache.py) | 通用 | 读取图像与标注、同步翻转、读写缓存，检查教师、图像、标注和张量是否匹配。 |
| [`student.py`](../ultralytics/models/rtdetr/kd/student.py) | 通用 | 提取学生训练特征和预测，将蒸馏损失加入原检测损失，并构建可独立部署的纯学生模型。 |
| [`trainer.py`](../ultralytics/models/rtdetr/kd/trainer.py) | 通用 | 将训练视图与对应缓存配对，调节蒸馏强度、记录指标、校验断点并导出学生权重。 |
| [`alignment.py`](../ultralytics/models/rtdetr/kd/alignment.py) | A、B | 按同一真实目标对齐师生各自匹配到的查询，标记未匹配目标，避免直接按查询序号配对。 |
| [`dome.py`](../ultralytics/models/rtdetr/kd/dome.py) | A | 加载并冻结 Dome 教师，映射十类标签、剔除填充查询，提取细尺度特征和预测。 |
| [`neighbor.py`](../ultralytics/models/rtdetr/kd/neighbor.py) | A | 筛选相邻目标对，计算局部点的实例归属、两框相向边界间隔及可选分类关系损失。 |
| [`spatial.py`](../ultralytics/models/rtdetr/kd/spatial.py) | B | 对齐 P2 和 f3 的局部分布，蒸馏可靠的类别响应，仅在教师定位更准时学习其框。 |
| [`shared_query.py`](../ultralytics/models/rtdetr/kd/shared_query.py) | C | 根据真实框生成共享参考框，让师生分别解码，并比较查询响应和 f3、f4 区域间的相似度。 |

## 4. 测试文件

本地 `tests/` 下共 **7 个文件、43 项测试**。仓库的 `.gitignore` 忽略该目录，单独克隆仓库时请跳过下方测试命令。这些文件用于检查代码修改后各功能是否正常，不参与正式训练或推理。

| 文件 | 测试数 | 检查内容 |
|---|---:|---|
| `test_kd_cache.py` | 3 | 更换权重或标注后旧缓存能否被识别，翻转视图是否对应，蒸馏系数是否按进度变化。 |
| `test_kd_cache_shapes.py` | 6 | 三套方案的缓存字段、张量形状、查询索引和空目标处理是否正确。 |
| `test_kd_dome.py` | 6 | 用模拟教师检查类别映射、动态查询、教师冻结、缓存生成和评估指标计算。 |
| `test_kd_neighbor.py` | 12 | 检查 A 的邻对筛选、四位置重排、边界间隔、分类筛选、梯度及消融开关。 |
| `test_kd_spatial.py` | 8 | 检查 B 的跨分辨率采样、教师可靠性筛选、定位优势条件及 A、B 共用的查询匹配逻辑。 |
| `test_kd_shared_query.py` | 5 | 检查 C 的共享参考框、独立解码、密集与空目标场景，以及异常后的钩子清理。 |
| `test_kd_student.py` | 3 | 对三套方案各做一次真实 FSV7 结构集成测试，用合成监督验证前向、反向及纯学生输出一致性。 |

在项目根目录运行全部测试，不会启动正式训练。

```powershell
python -B -m unittest discover -s tests -p "test_kd_*.py" -v
```
