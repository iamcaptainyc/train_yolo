# COCO 轿车朝向复核

在仓库的 `car_direction` 目录内执行。默认读取 `../yolo_datasets/coco_animals_vehicles_obstacles` 和 `../yolo_datasets/merged-car`，所有模型从本地加载。程序不会下载权重或安装依赖。

只选含 `1 car_head`、`2 car_tail`、`3 car_side` 的图，原始划分和 46 类 ID 表保持不变。每个轿车框独立复核，仅修改通过检查的方向 ID。坐标、行序、换行和其他类别的标注都保留。即使 bus 或 truck 框和轿车重合也不会动。无法确定的框在完整集保留原 ID。

## 复核方式

| 参数 | 方向证据 | 默认输出目录 |
|---|---|---|
| `--mode five` | CFV 特征匹配、KITTI、Orient Anything V2、DINOv3、Apollo-24 | `../yolo_datasets/coco_car_direction_five` |
| `--mode ensemble`（默认） | CFV、KITTI、Orient Anything V2 和 Apollo-24 关键点 | `../yolo_datasets/coco_car_direction` |
| `--mode pair` | CFV 特征匹配与 Orient Anything V2 | `../yolo_datasets/coco_car_direction_pair` |

### 五模型复核

程序按原图和标签行号对应每个轿车框。每个模型处理同一批框，已完成且来源和模型指纹一致的结果直接从 SQLite 读取。单个模型的中断不会丢失其他模型的进度。只有五个模型的结果都齐全、参考集复核达标后才导出。输出只含一份图片和一份标签，两份 YAML 使用不同清单。完整集包含待定框，可信集只收录全图的轿车框均通过判断的图片。

- CFV 仅按参考车辆特征匹配投一票。原始回归角留在逐框证据中，方便对比旧标签。
- KITTI 与 Orient Anything V2 分别用原框、补边、镜像等方式估计方向，经参考集对齐角度后判断。靠近分界或不同输入差异过大时弃权。
- DINOv3 分类头输出八个方向。左侧和右侧都计入车侧，斜前方的概率由车头和车侧平分，斜后方同理。三个视图合并后的最高概率至少为 0.65，前两名差值至少为 0.18，且没有强烈的视图冲突才投票。
- Apollo-24 用车灯、轮胎等关键点检查几何关系，原图和镜像必须同向。关键点不清楚就弃权。
- 在参考验证集上按模型和预测类别统计精确率。投票资格要求至少 15 次预测，关键点精确率至少 80%，其他模型至少 65%。权重为 `(正确数 + 1) / (预测数 + 2)`。每个模型至少一类有资格才能继续。
- 采纳需要至少三票同向，且占有效票权重的 70% 以上。同向票至少包含一个稳定角度，两个角度都支持时相差不能超过 25°。车头和车尾有直接冲突、关键点反对、框短边低于 16 像素等情况均保留原 ID。

如需补充 `VALIDATION.md`，只在最后执行一次 `validation_report.py`。没有额外测试集时省略 `--external`。

在 `decisions.csv` 查看 `model_evidence` 原始输出和 `model_votes` 投票状态。核验脚本会根据记录重新计算每一条决策，并逐行核对源标签。五模型核验结果单独保存在 `reports/independent_audit_five.json`。独立参考测试只衡量该测试集的效果，不能用它推断 COCO 的真实正确率。

### 四模型和双模型复核

四模型模式要求三个稳定角度一致，或两个稳定角度与可靠关键点一致且满足权重条件。可信关键点与方向冲突时保留原 ID。关键点在参考集上精度不足会自动退出表决。没有需要的权重时程序报出缺失项，模式由命令显式指定。

双模型模式针对原始 CFV 在低分辨率图片上偏向车尾的问题。对每个车辆框，从参考训练集找 13 张不同图片的相似车辆。默认至少 12 张方向相同，平均相似度达到同类校准门槛，并且 Orient Anything 在不同裁剪与翻转后给出相同方向的稳定结论才采纳。CFV 原始角度只供对照，不另计一票。用验证集校准各类相似度门槛，取方向正确且满足票数要求的样本相似度第 5 百分位。双模型发布还要求独立测试中采纳至少 100 个框，整体采纳精度不低于 95%，各方向至少 15 个采纳框且精度不低于 90%。

Orient Anything V2 的三个输入均保留长宽比，分别补黑边至长边的 1.25、1.4 和 1.35 倍，第三个输入左右翻转，再缩放到 280×280。用前 360 个角度得分的圆周加权均值求方向，分布过于分散时放弃表决。这些参数来自本项目参考验证集上的对照实验。

各模式的连续角度按相机视角对齐后，将角度折叠到 0° 到 180°。不超过 45° 为车头，至少 135° 为车尾，中间为车侧。距离分界 5° 内或裁剪间角度极差超过 20° 的角度不参与投票。框短边低于 16 像素自动保留原方向，限制只作用于自动修改和可信集。设置见 `configs/fusion.yaml`。

## 本地文件

| 内容 | 位置 | 来源 |
|---|---|---|
| CFV | `weights/cfv/convnext-multi-weak.pth` | [fort-cyber/car-orientation](https://github.com/fort-cyber/car-orientation) |
| Orient Anything V2 | `weights/orient/demo_ckpts/rotmod_realrotaug_best.pt` | [模型](https://huggingface.co/Viglong/OriAnyV2_ckpt) 和 [推理结构](https://github.com/SpatialVision/Orient-Anything-V2) |
| KITTI MultiBin | `weights/kitti/model.pkl` | [skhadem/3D-BoundingBox](https://github.com/skhadem/3D-BoundingBox) 的 VGG19-BN 二分箱模型 |
| DINOv3 主干 | `weights/dinov3/backbone/` 下的 `model.safetensors`、`config.json`、`preprocessor_config.json` | [ViT-L/16](https://huggingface.co/camenduru/dinov3-vitl16-pretrain-lvd1689m/tree/3c276edd87d6f6e569ff0c4400e086807d0f3881) |
| DINOv3 八方向 | `weights/dinov3/adapter/` 下的 `head_best.pt`、`label_map.json` 和 `lora_best/` 中的配置与 safetensors | [车辆方向适配器](https://huggingface.co/happyinhappy/dinov3-car-viewpoint/tree/ea8d5edb7fbba17dbad426a02a205afa7a9300b9) |
| Apollo-24 | `weights/keypoints/apollo24.pkl` | [OpenPifPaf 车辆关键点](https://github.com/DuncanZauss/openpifpaf_assets/releases/tag/v0.1.0) 的 `shufflenetv2k16-201113-135121-apollo.pkl.epoch290` |
| Apollo 几何模板 | `models/official/pif/constants.py` | [OpenPifPaf](https://github.com/openpifpaf/openpifpaf/blob/main/src/openpifpaf/plugins/apollocar3d/constants.py) 中的 CAR_POSE_24 |

这次 KITTI 使用 [Chaitanya89/3D-BoundingBox 公开副本](https://huggingface.co/Chaitanya89/3D-BoundingBox/tree/532c9c55ef7f5c2970014666c0e13b3d7beb5e57) 中的 `3D-BoundingBox/yolov3.weights/epoch_10.pkl`。归档内 `weights/epoch_10.pkl` 是空文件。实际参数文件为 369,102,945 字节，SHA-256 为 `0d755d5f4fcb2b10c17003ffad37bac9585a60340a7260131fd20fe72135a63b`。已核对网络结构与参考集表现，未能与作者网盘中的原文件比对。KITTI 只读取参数，输入为 BGR 图像，在 CPU 完成归一化后以连续 NCHW 张量推理。

五模型模式另用 transformers 和 safetensors。DINOv3 推理时将 LoRA 参数合入本地模型，原始权重文件保持不变。使用前请核对上游模型的许可。本次按非商业用途使用。

使用现有 PyTorch、torchvision、NumPy、Pillow、OpenCV、PyYAML、tqdm 和 filelock 环境。模型快照、第三方代码、数据、缓存和日志都不会提交。使用项目现有的 `vehicle_pose.py`、`merge_yolo_ids.py` 和 `configs/coco_sentry46.yaml`。图片、缓存和最终输出需要在同一个文件系统，以便使用硬链接和目录重命名。

## 命令

```bash
cd /root/autodl-tmp/capt/code/train_yolo/car_direction

# 只检查数据集，生成缓存清单
python run.py --prepare
python diagnostics.py

# 五模型模式。首次直接执行第二条也会先验证
python run.py --mode five --calibrate-only
python run.py --mode five
python verify.py --output ../yolo_datasets/coco_car_direction_five

# 如需在额外的有标注测试集上评估，先计算该测试集的缓存
python check_external.py ../yolo_datasets/车头补充12_17 --mode five
python audit_changes.py --mode five --external ../yolo_datasets/车头补充12_17
# 需要同一批图片的双模型输出才添加 --compare-pair
python validation_report.py --output ../yolo_datasets/coco_car_direction_five --external ../yolo_datasets/车头补充12_17 --compare-pair ../yolo_datasets/coco_car_direction_pair

# 双模型模式
python run.py --mode pair --calibrate-only
python run.py --mode pair
python verify.py --output ../yolo_datasets/coco_car_direction_pair

# 四模型模式
python run.py --mode ensemble
python verify.py
```

默认用参考数据集的 val 做角度校准，test 独立检验。参考集合之间及与待处理图片之间排除硬链接和内容完全相同的图片。精度按自动采纳的框统计，同时报告覆盖率。参考集成绩不能当作 COCO 人工复核精度。

计算中断可重跑原命令。已完成的推理按模型版本和源文件标识缓存在 `cache/*.sqlite`。原图路径、文件状态或标签发生变化会重新计算对应条目。输出目录必须是新目录，脚本不会覆盖已发布的数据集。若只需验收已有结果，运行 `verify.py --output 路径`。

## 交付文件

- `data.yaml` 列出全部含轿车的图片，`data_trusted.yaml` 只列出图内所有轿车框都通过复核的图片。两个清单共用图片和标签。
- `images/` 使用原图硬链接，`labels/` 为独立文件。不要原地改写图片像素，否则源图也会变化。
- `REPORT.md` 和 `report.json` 记录方向变更、类别分布、复核理由、参考指标和模型版本。
- `decisions.csv` 按图片及原标签行号保留每个轿车框的新旧方向和判断证据。示例在 `preview/`，包括全图和对应框放大图。
- 独立复核逐文件比较原始标签和输出，核对清单、硬链接、坐标、非轿车标签以及总数。结果在 `reports/independent_audit.json`。

可用 `python -m unittest discover` 验证规则和导出。缩小图实验用 `python stress.py cfv`。相似车对照用 `python check_reference.py --source`。以上两项诊断不会改动数据集。

双模型运行结束后，可以继续复核原标签改动和大小敏感性。下面的补充测试集仅用于评估，不用于训练和校准。

```bash
python check_scale.py
python check_external.py ../yolo_datasets/车头补充12_17
python audit_changes.py --external ../yolo_datasets/车头补充12_17
python validation_report.py --external ../yolo_datasets/车头补充12_17
```

最后一条在通过独立校验的输出目录生成 `VALIDATION.md`。没有额外测试集时，可省略第二条，后两条去掉 `--external` 参数。双模型模式的 `reports/calibration_pair.json` 与 `cache/` 需要属于同一次数据准备流程。

## 车辆部件对照实验

从 `car_direction` 运行。此命令只评估已标注的车框，不写入任何数据集，不调用发布流程。先准备五模型参考缓存及 `reports/calibration_five.json`。补充集需已有 `check_external.py --mode five` 的缓存。

使用 [RealCars YOLO11s-seg 800](https://huggingface.co/datasets/liokingo/shapenet-cars-textured-renders) 的 `weights_realcars/best_yolo11s_seg_realcars_800.pt`，本地存放到 `weights/parts/`。脚本核对指定权重的 SHA-256，并从同一个原始车框裁图，只缓存部件置信度、掩码面积和几何信息。

```bash
python parts_eval.py
# 同时报告已缓存的补充集
python parts_eval.py --external ../yolo_datasets/车头补充12_17
```

- `legacy` 复现原五模型评测，用 CFV 首次预测模拟起始标签。测试集真值不参与方向判定。
- `angular` 是独立的全框对照。在验证集上用三路角度、DINOv3 折叠后的五档方向分数和有效的 Apollo 关键点预测拟合三类得分。关键点缺失时其输入为零。
- 每种基线固定后，分别加入中网、其余 20 类部件和全部 21 类部件。按验证图片分五折选岭回归强度，拟合方向得分的残差。中网缺失时，仅用中网的对照与基线一致。所有方向得分只用于排序。
- 结果在 `reports/parts_ab/REPORT.md`，逐框出处、原始行号及各方案判定在 `test.csv` 和可选的 `external.csv`。`summary.json` 保存混淆矩阵与分组统计，`fit.json` 保存本次验证集拟合的系数。报告只衡量给定真实框时的方向分类效果。不同来源的测试集独立统计。

## COCO 轿车小框过滤与六模型加权投票

在 `car_direction` 内使用前面已经生成的五模型预测缓存、`reports/calibration_five.json` 和部件对照实验缓存。使用同一份来源和验证集。部件模型只补算入选框缺失的结果，不自动下载。在新目录导出，原图硬链接，标签独立写入。

```bash
python relabel_six.py --source ../yolo_datasets/coco_animals_vehicles_obstacles \
  --output ../yolo_datasets/coco_car_direction_six --min-short-px 16
python relabel_six.py --verify-only --output ../yolo_datasets/coco_car_direction_six
```

- 只输出原先含编号 1、2、3 的轿车图片，保留原划分。按原图上的框宽和高取较短边，删除小于阈值的轿车标签行。保留 16 像素边界，消除 YOLO 小数序列化带来的十亿分之一像素误差。其他类别行和保留框坐标必须逐字节一致。
- CFV、KITTI、Orient Anything、DINOv3 各自从本模型角度或方向特征独立投一票。CFV 同一主干的相似车特征只在该路使用。Apollo-24 依关键点几何判向。RealCars 检出中网必投车头，未检出就不投车头。其余部件组合由验证集校准，车尾需后备箱、后保险杠或后窗证据，车侧需侧面结构或前后轮。前后灯不参与 RealCars 方向投票。关键点和部件缺少证据时记中性票。
- 按验证图片分五折，按模型及所投类别统计准确票数占比作为权重。每个框都重新判向，旧 ID 仅作对照。单路权重不超过其他有效票合计，最终方向至少两路支持。先比权重和，同分再比支持数，仍相同按类别 ID 排序。
- `data.yaml` 列出所有入选图片，`data_nonempty.yaml` 排除删框后空标签的图片，两者共享图片和标签。`REPORT.md` 和 `report.json` 汇总统计，`decisions.csv` 记录每个车框的去留、分数、逐路票与权重。票值 0 为中性，空值为小框未参与。删除小框只改标注，图中仍有小车像素。
