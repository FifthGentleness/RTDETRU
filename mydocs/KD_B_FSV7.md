# 方案 B｜高分辨率 FSV7 向 640 学生的局部空间分布与响应蒸馏

**这条路线可以直接使用本地权重做小规模检查。** 教师和学生默认都从原始 FSV7 的 `best.pt` 加载，教师固定以 960×960 读取原图，学生以 640×640 学习。因此第一组实验属于同权重起点的跨分辨率自蒸馏。教师没有经过 960 专项适配，能否在密集小目标上提供更准的监督需要先验证。

**当前验证范围**　用本地权重及一张真实训练图，在临时目录验证了原图与翻转缓存、学生前向和反向、断点加载与纯学生导出，并用一张验证图检查了四种推理组合。未执行优化器更新。小样本测试只用于确认流程。另两条路线见[方案 A](KD_A_Dome.md)和[方案 C](KD_C_SharedQuery.md)。

研究假设是高分辨率视图能提供更细的局部空间信息。学生在 P2 学习目标周围能量的相对分布，经 SPD 与多尺度融合后在 f3 再接受一次监督，最后只在可靠匹配上移交 D3 的类别和定位知识。可与 [ScaleKD，CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Zhu_ScaleKD_Distilling_Scale-Aware_Knowledge_in_Small_Object_Detector_CVPR_2023_paper.pdf) 比较尺度信息的利用方式。本实现没有复现其完整训练流程。局部能量分布也不能直接解释为网络的注意力权重。

## 1　代码与数据流

|环节|入口|行为|
|---|---|---|
|配置|[b_fsv7.yaml](../ultralytics/cfg/kd/b_fsv7.yaml)|指定权重、训练结构、推理结构、两个分辨率及损失系数|
|提取|[cache_teacher.py](../tools/kd/cache_teacher.py) · [cache.py](../ultralytics/models/rtdetr/kd/cache.py)|教师 eval、冻结、无梯度，对 train 原图和翻转图逐张计算|
|配对|[alignment.py](../ultralytics/models/rtdetr/kd/alignment.py) · [student.py](../ultralytics/models/rtdetr/kd/student.py)|教师与学生独立匈牙利匹配，按同图 GT 行对齐，学生沿用原损失的匹配结果|
|损失|[spatial.py](../ultralytics/models/rtdetr/kd/spatial.py)|局部空间 KL、逐类 Bernoulli KL、教师具有定位优势时的框监督|
|训练与导出|[train_kd.py](../train_kd.py) · [trainer.py](../ultralytics/models/rtdetr/kd/trainer.py)|单设备训练、有效监督计数、导出纯学生|
|评估与测试|[eval_matrix.py](../tools/kd/eval_matrix.py) · `test_kd_spatial.py`|固定权重切换四种推理组合，测试匹配、梯度、缓存分辨率与筛选规则|

每一对视图都从同一原始图像独立缩放，使用 OpenCV 双线性插值、RGB、正方形拉伸和 [0,1] 归一化。水平翻转时同步变换归一化框的中心横坐标。默认学生随机选取两个缓存视图之一，翻转概率 0.5。启用未同步的随机裁剪、颜色变换或 Mosaic 会使缓存失效。无蒸馏对照也要使用此数据流。

|观测点|教师张量，略去 batch|学生张量|传递内容|
|---|---|---|---|
|第 2 层 WCAF 输出 P2|128 × 240 × 240|128 × 160 × 160|每个 GT 的 25 维局部分布|
|第 17 层 CCFFP2V7 输出 f3|256 × 120 × 120|256 × 80 × 80|融合后的 25 维局部分布|
|第 24 层 RTDETRDecoder 的 D3|300 个普通查询|300 个普通查询|每个 GT 对应的原始十类 logits、归一化框和匹配 ID|

[训练结构](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7.yaml)保留原始 Encoder、D1–D3 辅助监督及去噪损失。KD 不读取 DN 槽位，教师不融合 D2，不用 Query 序号直接配对。学生前向结束后移除特征钩子。仅评估时加载[可配置推理结构](../ultralytics/cfg/models/rt-detr/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7-DecoderClassFusion-Configurable.yaml)。B 不引入额外可训练参数。

## 2　损失定义

对 GT $i$ 的师生匹配框分别记为 $b_i^T,b_i^S$。匹配代价沿用本地 Focal 分类、L1 和 GIoU，系数依次为 2、5、2。定义 $q_i=\mathrm{IoU}(b_i^T,g_i)$。每一项先在图内按 $q_i$ 加权并除以有效权重和，再对当前批次中该项有监督的图片取平均。该项全空时置零。

|作用范围|有效条件|
|---|---|
|P2、f3|教师已匹配、预测最高分类为真类、$q_i\ge0.50$。学生未匹配的 GT 也可参与|
|分类|以上条件成立，且学生 D3 匹配同一个 GT|
|定位|以上分类条件成立，且 $q_i>\mathrm{IoU}(b_i^S,g_i)+0.05$。筛选使用停止梯度的学生框|

**局部分布。** 每层先沿通道计算均方根能量 $E(x,y)=\sqrt{\mathrm{mean}_c F_c(x,y)^2+10^{-8}}$。将 GT 宽高扩大至 1.5 倍，均分为 5×5 个小格。师生按相同归一化小格中心双线性采样，越界时取边界值。对得到的 25 维向量 $e$ 做局部标准化，保留形状差异并抑制幅值差异。

$$p=\mathrm{softmax}\left(\frac{e-\bar e}{\tau\sqrt{\mathrm{mean}((e-\bar e)^2)+10^{-6}}}\right),\quad
\ell_{\mathrm{sp}}=\tau^2 D_{\mathrm{KL}}(p_T\Vert p_S),\quad \tau=1.$$

**响应与定位。** 十类独立 sigmoid 与检测头一致。设 $u^m_c=\sigma(z^m_c/T)$，$m\in\{S,T\}$，$T=2$。定位框采用归一化中心和宽高。

$$\ell_{\mathrm{cls}}=\frac{T^2}{10}\sum_c D_{\mathrm{KL}}(\mathrm{Bern}(u^T_c)\Vert\mathrm{Bern}(u^S_c)),$$

$$\ell_{\mathrm{box}}=5\|b^S-b^T\|_1+2(1-\mathrm{GIoU}(b^S,b^T)).$$

**联合目标。** 原检测损失保持原权重。以下系数是初始实验设置，$\rho(t)$ 在前 15% 训练进度线性升高，中间保持 1，末 20% 线性退火。

$$L=L_{\mathrm{det}}+\rho(t)(0.25L_{\mathrm{P2}}+0.25L_{\mathrm{f3}}+0.25L_{\mathrm{cls}}+0.50L_{\mathrm{box}}).$$

## 3　复现步骤

在项目根目录、当前项目 Python 环境执行。先核对 `dataset/data.yaml` 的十类顺序及 `images/train`、`labels/train`、验证集路径。只加载来源可信的权重。

### 3.1 先做检查，无须启动训练

~~~powershell
# 以下单测脚本仅在本地保留，克隆仓库后可跳过此行。
python -B -m unittest discover -s tests -p test_kd_spatial.py -v
python train_kd.py --config ultralytics/cfg/kd/b_fsv7.yaml --no-kd --check
python tools/kd/cache_teacher.py --config ultralytics/cfg/kd/b_fsv7.yaml --device cpu --limit 2
~~~

第二行检查初始化和全训练集标签，第三行只缓存两张训练图的四个视图。建议先按原生 300 查询比较同一权重在 640、800 和 960 的验证 AP、AP75，并补查小目标同类 R75。可在单独的 Python 脚本中执行以下验证，`device` 可替换为 `'cpu'`。这一步与原有 780→300 融合推理分开记录。

~~~python
from ultralytics import RTDETR

if __name__ == "__main__":
    for size in (640, 800, 960):
        model = RTDETR("runs/train/rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7/weights/best.pt")
        metrics = model.val(data="dataset/data.yaml", imgsz=size, batch=1, device="0",
                            workers=0, plots=False, half=False, name=f"fsv7-native-{size}")
        print(size, metrics.box.map50, metrics.box.map75, metrics.box.map)
~~~

高分辨率可能引入尺度漂移。若局部定位优势不足，可从原始权重分叉，只在 train 以选定尺寸有监督适配 30–50 轮，建议 AdamW、初始学习率 1e-5 至 2e-5、预热 300 批次。复测后只更改 `teacher.weights` 和 `teacher.imgsz`，学生 `init` 仍指向同一个原始权重，另选缓存目录。若优势依旧不足，将该教师保留为弱教师对照。

### 3.2 生成完整缓存并核查

~~~powershell
python tools/kd/cache_teacher.py --config ultralytics/cfg/kd/b_fsv7.yaml --device cuda:0
python train_kd.py --config ultralytics/cfg/kd/b_fsv7.yaml --device 0 --check
~~~

默认缓存位于 `runs/kd-cache/b_fsv7`。本地 6,471 张训练图对应 12,942 个视图，生成器会检查已有记录并跳过可复用视图。每个 GT 存两组 25 维分布、十类 logits、四个框坐标及一个索引，FP32 加 int64 的数值载荷约 264 B/GT，另计每图查询数、签名及压缩开销。禁止混入验证集。更换权重、尺寸、类别顺序、`grid`、`context` 或 `spatial_temperature` 必须更换缓存目录，生成与读取可用相同的 `--cache` 参数。图像字节和有序 GT 摘要用于拒绝失效记录。

### 3.3 确认资源后再开始配对训练

以下两条命令分别启动正式训练。默认微调 40 轮、batch 4、FP32、AdamW、初始学习率 1e-5、余弦终点系数 0.1、权重衰减 1e-4。当前仓库的 `warmup_epochs=300` 按**批次**计数，偏置预热从零开始。先在最密集图像上核查峰值，本机 4 GiB GPU 未验证可承载该设置。显存不足时配对调小 `--batch`，Windows 多进程不稳定可用 `--workers 0`。缓存模式不要求训练时同时驻留两个模型。

~~~powershell
python train_kd.py --config ultralytics/cfg/kd/b_fsv7.yaml --device 0 --name kd-b-control --no-kd
python train_kd.py --config ultralytics/cfg/kd/b_fsv7.yaml --device 0 --name kd-b
~~~

训练目录中 `kd.yaml` 记录方案和缓存标识，`results.csv` 的 `kd/*`、`*_weighted`、`*_count` 分别记录原始损失、加权损失与每批平均有效实例数。检查定位筛选率和各项数量级。中断时用相同配置和覆盖参数追加 `--resume runs/train/kd-b/weights/last.pt`，仅适用于仍有优化器状态的训练断点。随机初始化对照需两组同时添加 `--scratch` 并另设从头训练的学习率、轮数与预热预算。

### 3.4 评估部署权重

训练结束自动生成 `weights/last-student.pt` 与 `weights/best-student.pt`。以下使用固定末轮 EMA。若训练目录自动递增，按实际目录改路径。输出 JSON 路径须尚未存在。

~~~powershell
python tools/kd/eval_matrix.py --weights runs/train/kd-b-control/weights/last-student.pt --config ultralytics/cfg/kd/b_fsv7.yaml --device 0 --batch 4 --output runs/kd-eval/b-control.json
python tools/kd/eval_matrix.py --weights runs/train/kd-b/weights/last-student.pt --config ultralytics/cfg/kd/b_fsv7.yaml --device 0 --batch 4 --output runs/kd-eval/b-kd.json
~~~

|出口|候选与保留|分类分数|
|---|---|---|
|E00|300|D3|
|E01|300|0.6 D2 + 0.4 D3|
|E10|780 → 300|D3|
|E11|780 → 300|0.6 D2 + 0.4 D3|

每种出口的框均来自 D3，扩展时按 D3 选择，融合使用同一槽位的概率。`cases` 中 AP 为 0–1 小数。主效应为相同出口下两份 JSON 的 AP 差乘 100，单位为百分点。单份文件的 `delta_pp` 显示推理策略贡献。上一章 `runs/val/exp9/run_info.json` 的 E11 AP50 52.94%、AP 33.15% 仅作历史起点。

## 4　建议消融与判定

|组别|`gains` 按 p2、f3、cls、box 顺序|目的|
|---|---|---|
|同预算对照|0 / 0 / 0 / 0|隔离继续微调及受限增强的影响|
|单层|0.25 / 0 / 0 / 0 或 0 / 0.25 / 0 / 0|区分骨干与融合层作用|
|双层|0.25 / 0.25 / 0 / 0|检验局部空间知识|
|仅响应|0 / 0 / 0.25 / 0.5|检验匹配后分类和框监督|
|去除框项|0.25 / 0.25 / 0.25 / 0|检验定位优势筛选后的增量|
|完整方案|0.25 / 0.25 / 0.25 / 0.5|与各对照同出口比较|

先固定种子 0 筛查，再对关键结论使用 0、1、2 成对复验。单因素改变 `context` 为 1/1.5/2，`grid` 为 3/5/7，`box_advantage` 为 0/0.05/0.10。最后一项取零仍要求教师严格占优。建议补充短边 <8 px、同格近邻双检率、AP75 与局部分布热图。现有五列标签不含遮挡等级，按遮挡分组需恢复原始标注。若只看到局部 KL 降低，或 E11 提升完全来自额外训练，则不能将精度提升归因于蒸馏。
