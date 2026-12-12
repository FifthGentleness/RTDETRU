# 方案 A｜Dome-DETR-M 到 FSV7 的细粒度实例归属与相邻边界蒸馏

本方案研究一个具体问题。两个航拍小目标投影到同一块 8×8 像素区域时，学生能否利用教师的细尺度特征区分实例，并更准确地预测两框相向的边界？

**当前验证范围**　已用模拟 Dome 输出测试类别映射、动态查询与缓存，用真实 FSV7 结构和合成教师目标验证反向传播及纯学生导出。工作区尚缺官方 Dome 仓库和 VisDrone 权重，待按第 2 节验证真实教师。另两条路线见[方案 B](KD_B_FSV7.md)和[方案 C](KD_C_SharedQuery.md)。

- **教师**采用 [Dome-DETR-M](https://github.com/RicePasteM/Dome-DETR) 的 VisDrone 权重，输入 800，冻结参数和 BN，先离线计算训练目标。
- **学生**采用原始 FSV7，输入 640，训练时 300 个正常 Query，保留原生去噪和检测损失。默认从第 265 轮 `best.pt` 微调。
- **训练增量**包括第 17 层 f3 的四位置读出、D3 相向边间隔损失，可额外启用 D3/D2 分类关系蒸馏。读出分支训练时有 32,768 个参数，部署使用导出的纯学生权重。
- **推理基准**沿用 `runs/val/exp9/run_info.json` 的 780→300 QEPF。D3 先选框，沿相同槽位按 0.6/0.4 融合 D2/D3 概率。历史 AP50 为 52.94%，AP 为 33.15%。教师表现及蒸馏增量须另行实测。

## 1. 文件与环境

|用途|位置|
|---|---|
|方案入口和可调参数|[a_dome.yaml](../ultralytics/cfg/kd/a_dome.yaml)|
|教师桥接|[dome.py](../ultralytics/models/rtdetr/kd/dome.py)|
|实例匹配|[alignment.py](../ultralytics/models/rtdetr/kd/alignment.py)|
|近邻、相位、间隔与分类|[neighbor.py](../ultralytics/models/rtdetr/kd/neighbor.py)|
|验证、缓存、学生训练、四出口评估|[audit_teacher.py](../tools/kd/audit_teacher.py) · [cache_teacher.py](../tools/kd/cache_teacher.py) · [train_kd.py](../train_kd.py) · [eval_matrix.py](../tools/kd/eval_matrix.py)|
|CPU 算法测试|`test_kd_neighbor.py`|

所有命令在本项目根目录执行。教师侧按官方仓库说明准备独立 Python 环境，包含匹配所需的 SciPy。学生训练和四出口评估切回本项目 RT-DETR 环境。两边通过缓存传递知识，无须在训练中同时加载两个模型。

1. 将 [官方仓库](https://github.com/RicePasteM/Dome-DETR) 放在 `external/Dome-DETR`，或修改 `teacher.repo`。`teacher.config` 指向该仓库的 `configs/dome/Dome-M-VisDrone.yml`。
2. 从 [作者权重目录](https://huggingface.co/RicePasteM/Dome-DETR/tree/main/best_ckpts_dome_2026) 获取 `dome-m-visdrone_converted.pth`，放到本项目 `weights/`，或修改 `teacher.weights`。仅使用来源可信的配置和权重，保存仓库版本和文件哈希，核实 val 未参与梯度更新。
3. [教师数据配置](https://github.com/RicePasteM/Dome-DETR/blob/master/configs/dataset/visdrone_detection.yml) 中有效原类编号为 1–10。桥接代码检查 12 通道输出，先用 `batch_queries_num` 去掉补齐槽位，再保留第 1–10 通道并映射到本地 0–9。不可把第 0 或 11 通道当作普通目标。
4. 确认 `data` 指向本地 `dataset/data.yaml`，`init` 为原始 FSV7 权重，`student` 为无推理融合的训练结构，`inference` 为可配置的融合结构。Dome 输入尺寸和预生成锚点配置需匹配。

## 2. 复现实验顺序

### 2.1 核查教师与生成缓存

在教师环境执行。第一次可在审计命令添加 `--limit 4` 并另用输出文件，确认映射正确后再跑全量。

~~~powershell
python tools/kd/audit_teacher.py --config ultralytics/cfg/kd/a_dome.yaml --device cuda:0 --output runs/kd-audit/a.json
python tools/kd/cache_teacher.py --config ultralytics/cfg/kd/a_dome.yaml --device cuda:0
~~~

先读审计 JSON，再决定是否生成正式缓存。缓存命令也可先加 `--limit 2` 验证两张图，再移除该选项继续。全量验证应看到 `protocol.complete=true`、548 张图、38,759 个 GT。输出指标以 0–1 表示。检查教师 Top-300 AP、AP75 和小目标同类 R75，也检查未截断候选的覆盖。作者原始指标和本地评价器存在差异，不能直接拿作者表中的 AP 减去 33.15%。如果有效邻对很少，首先检查类别映射、尺寸与视图，再判断教师是否值得使用。

仅缓存 train。教师和学生从原图产生对应的原始、水平翻转视图，使用相同的归一化 GT。改动图像、标注、教师、几何设置或影响邻对及归属分布的参数后，应在新目录重新生成缓存，避免旧点位与新视图错配。不要在读取缓存后叠加未同步的裁剪、仿射、Mosaic 或颜色扰动。

### 2.2 学生环境验证与微调

~~~powershell
# 以下单测脚本仅在本地保留，克隆仓库后可跳过此行。
python -B -m unittest discover -s tests -p test_kd_neighbor.py -v
python train_kd.py --config ultralytics/cfg/kd/a_dome.yaml --device 0 --check
python train_kd.py --config ultralytics/cfg/kd/a_dome.yaml --device 0 --no-kd --name kd-a-control
python train_kd.py --config ultralytics/cfg/kd/a_dome.yaml --device 0 --name kd-a
~~~

`--check` 会验证权重与完整缓存，不启动训练。尚无缓存时可运行 `--no-kd --check` 只检查纯学生路径。最后两行分别启动同视图、同起点的无蒸馏对照和主实验。默认 40 轮，batch 4，AdamW 初始学习率 1e-5，衰减终点系数 0.1，权重衰减 1e-4，预热 300 **批次**，偏置预热从零开始。显存不足时先将对照与主实验的 batch 一起调为 1 或 2，再检查最密批次。离线缓存降低双模型驻留压力，仍需实测学生自身峰值。若要改为随机初始化，成对加入 `--scratch`，另建配置并显式设置从头训练轮数、学习率和预热，不能用微调配方直接比较。

### 2.3 同一权重的四出口评估

取各自训练目录下的 `weights/last-student.pt` 作为固定末轮对比，`weights/best-student.pt` 可作次要结果。若目录名已被自动递增，替换为实际输出路径。

~~~powershell
python tools/kd/eval_matrix.py --weights runs/train/kd-a-control/weights/last-student.pt --config ultralytics/cfg/kd/a_dome.yaml --device 0 --batch 4 --output runs/kd-audit/a-control.json
python tools/kd/eval_matrix.py --weights runs/train/kd-a/weights/last-student.pt --config ultralytics/cfg/kd/a_dome.yaml --device 0 --batch 4 --output runs/kd-audit/a-kd.json
~~~

比较 300 D3、300 融合、780→300 D3、780→300 融合。主效应用同一出口下 KD 减无 KD 微调。另报告 KD 直接减原始 exp9，区分额外训练与蒸馏本身带来的收益。

## 3. 训练目标如何计算

### 3.1 同一 GT 对接两套无序 Query

师生各自进行匈牙利匹配，按图内 GT 身份取对应行。教师有效 Query 数与学生不同也可配对。教师、学生 D3 及可选 D2 分别提供 `boxes[N,4]`、`logits[N,10]`、`query_id[N]`。框为归一化 cxcywh，缺失行置零且 ID 为 −1。学生的 DN 查询不进入 KD，原检测与辅助损失保留。

对每个小目标（学生输入尺度下 √面积 <32 px），在同图所有 GT 中寻找中心切比雪夫距离位于 [2,16] px 的最近邻。等距按 GT 行号打破平局，合并双向重复边。允许较大的邻居。两端在同一个 f3 网格时系数为 2，否则为 1，再除以两端邻接度乘积的平方根。教师须有匹配、类别正确且 IoU≥0.5。`identity_margin` 大于 0 时，教师框与本 GT 的 IoU 还须比与其余 GT 的最大 IoU 高出指定量。

### 3.2 f3 四位置实例归属

训练期 `PhaseReadout` 使用无偏置 1×1 卷积将 256 通道映射至 4×32 通道，按原 SPD 的行列相位顺序 (0,0)、(1,0)、(0,1)、(1,1) 重排为 32×160×160。教师取 stride 4 的 200×200 特征，两边在各自通道空间内计算相似度。

对每个邻对的两个 f3 中心格，各取 3×3 邻格并细分到步长 4。去重后至多 72 个点，保留落在任一端 1.5 倍扩张框内的点，去掉第三个 GT 覆盖的位置。`neighbor_teacher_targets` 额外接受归一化 `ignore_boxes`，本地五列标签没有原始忽略区，默认未提供。采样采用相同归一化位置和双线性插值。

对于点 p，记 v 为采样向量，a、b 为两实例的中心向量。归属概率为

$$P(p)=\sigma\left(\frac{\cos(v,a)-\cos(v,b)}{\tau}\right),\qquad \tau=0.15.$$

仅使用具备至少 4 个有效点、教师概率极差至少 0.15 的可靠邻对。每对对点取 Bernoulli KL 的均值，方向为教师到学生。`neighbor_pairs` 存 GT 索引，`neighbor_points` 存步长 4 网格的扁平点位（−1 表示无效），`neighbor_prob` 存教师软归属，`neighbor_valid` 标记非退化教师特征对应的点。无需保存整幅 P2 特征图。相位损失不要求学生已经在 D3 检出两端。

### 3.3 有符号相向边界间隔

沿两 GT 中心差绝对值更大的轴测量，平局取 x。方向和端点身份由 GT 固定。将两框相向边的间隔除以 GT 在该轴平均长度，分母下限为 4 px。记归一间隔为 Δ，负数表示投影重叠。学生两端均匹配后，默认仅在下式成立时学习教师。

$$|\Delta_S-\Delta_G|-|\Delta_T-\Delta_G|>0.05.$$

此时优化 SmoothL1(Δ_S−Δ_T)，β=0.1。相对间隔无法惩罚两个框共同平移，原始单框损失始终保留。相邻框的投影重叠不能作为实际遮挡标签。

### 3.4 可选分类关系及联合训练

对每个真类 y，与其余各类 k 比较 `sigmoid((z_k−z_y)/T)`，T=2。教师的真类相对最强竞争类的间隔必须更大。逐类 Bernoulli KL 乘 T²，以教师 IoU 加权。D2 只使用仍与 D3 同槽同 GT 的实例。训练的 D2 系数为 0.5，与推理的分类融合比例独立。

$$L=L_{det}+\rho(t)(0.25L_{phase}+0.50L_{gap}+0.00L_{cls}).$$

默认前 15% 线性提高蒸馏强度，末 20% 降至零。权重是实验起点。空 GT、无邻对、未匹配或未通过门控时，对应损失返回与学生计算图相连的零值。检查有效样本数，避免将持续为零的损失视作有意义的消融。

## 4. 消融与失败判据

复制方案 YAML 并另设实验名。修改 `params.radius`、`min_distance`、`small_size` 或 `phase_temperature` 会改变缓存内容，需重新生成。`phase_target` 和 `gap_target` 可直接复用同一份缓存。`gains` 是损失系数，`params` 决定取样和监督方式。

|实验|设置|能检验什么|
|---|---|---|
|无 KD|`--no-kd`|相同视图的额外训练效果|
|仅归属|`gains: {phase: 0.25, gap: 0.0, cls: 0.0}`|融合表征能否保留格内差异|
|仅边界|`gains: {phase: 0.0, gap: 0.5, cls: 0.0}`|双端边界几何是否起作用|
|两个主项|默认配置|相邻实例区分能否转化成定位改善|
|增加分类|`gains.cls: 0.1`，分别试 `params.d2_weight` 为 0 和 0.5|D3 与 D2 辅助监督的区别|
|归属反证|`params.phase_target` 取 `gt`、`gt_filtered`、`shuffle`|全部邻对按中心距离生成 GT 软归属、教师筛样后改用 GT、仅打乱每对内有效点的教师归属|
|边界反证|`params.gap_target` 取 `gt`、`gt_filtered`、`teacher_all`|全体可匹配 GT 间隔、教师优势筛样后改用 GT、保留可靠性但移除优势门控|

GT 消融使用同一缓存工作流，无须对不同目标类型重复生成缓存。若只想验证完全不依赖教师的纯检测对照，使用 `--no-kd`。同格加权、可靠门槛和温度建议单因素调节。除总体 AP 外，建议另统计短边 <8 px 同类 R75、同格近邻双检率、间隔误差与符号错误率。如果教师筛样后换为 GT 与教师软目标同样有效，应将收益归因于筛样或几何监督。若读出分支有效而纯学生指标不升，不能据此宣称部署模型已经改善。
