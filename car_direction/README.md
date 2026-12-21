# COCO 轿车朝向复核

在仓库的 `car_direction` 目录内执行。默认读取 `../yolo_datasets/coco_animals_vehicles_obstacles` 和 `../yolo_datasets/merged-car`，所有模型从本地加载。程序不会下载权重或安装依赖。

只选含 `1 car_head`、`2 car_tail`、`3 car_side` 的图，原始划分和 46 类 ID 表保持不变。每个轿车框独立复核，仅修改通过检查的方向 ID。坐标、行序、换行和其他类别的标注都保留。即使 bus 或 truck 框和轿车重合也不会动。无法确定的框在完整集保留原 ID。

## 两种复核方式

| 参数 | 方向证据 | 默认输出目录 |
|---|---|---|
| `--mode ensemble`（默认） | CFV、KITTI、Orient Anything V2 和 Apollo-24 关键点 | `../yolo_datasets/coco_car_direction` |
| `--mode pair` | CFV 特征匹配与 Orient Anything V2 | `../yolo_datasets/coco_car_direction_pair` |

完整模式要求三个稳定角度一致，或两个稳定角度与可靠关键点一致且满足权重条件。可信关键点与方向冲突时保留原 ID。关键点在参考集上精度不足会自动退出表决。没有需要的权重时程序报出缺失项，模式由命令显式指定。

双模型模式针对原始 CFV 在低分辨率图片上偏向车尾的问题。对每个车辆框，从参考训练集找 13 张不同图片的相似车辆。默认至少 12 张方向相同，平均相似度达到同类校准门槛，并且 Orient Anything 在不同裁剪与翻转后给出相同方向的稳定结论才采纳。CFV 原始角度只供对照，不另计一票。用验证集校准各类相似度门槛，取方向正确且满足票数要求的样本相似度第 5 百分位。双模型发布还要求独立测试中采纳至少 100 个框，整体采纳精度不低于 95%，各方向至少 15 个采纳框且精度不低于 90%。

Orient Anything V2 的三个输入均保留长宽比，分别补黑边至长边的 1.25、1.4 和 1.35 倍，第三个输入左右翻转，再缩放到 280×280。用前 360 个角度得分的圆周加权均值求方向，分布过于分散时放弃表决。这些参数来自本项目参考验证集上的对照实验。

两种模式按相机视角对齐后，将角度折叠到 0° 到 180°。不超过 45° 为车头，至少 135° 为车尾，中间为车侧。距离分界 5° 内或裁剪间角度极差超过 20° 的角度不参与投票。框短边低于 16 像素自动保留原方向，限制只作用于自动修改和可信集。设置见 `configs/fusion.yaml`。

## 本地文件

| 内容 | 位置 | 来源 |
|---|---|---|
| CFV | `weights/cfv/convnext-multi-weak.pth` | [fort-cyber/car-orientation](https://github.com/fort-cyber/car-orientation) |
| Orient Anything V2 | `weights/orient/demo_ckpts/rotmod_realrotaug_best.pt` | [模型](https://huggingface.co/Viglong/OriAnyV2_ckpt) 和 [推理结构](https://github.com/SpatialVision/Orient-Anything-V2) |
| KITTI MultiBin | `weights/kitti/model.pkl` | [skhadem/3D-BoundingBox](https://github.com/skhadem/3D-BoundingBox) 的 VGG19-BN 二分箱模型 |
| Apollo-24 | `weights/keypoints/apollo24.pkl` | [OpenPifPaf 车辆关键点](https://github.com/DuncanZauss/openpifpaf_assets/releases/tag/v0.1.0) 的 `shufflenetv2k16-201113-135121-apollo.pkl.epoch290` |
| Apollo 几何模板 | `models/official/pif/constants.py` | [OpenPifPaf](https://github.com/openpifpaf/openpifpaf/blob/main/src/openpifpaf/plugins/apollocar3d/constants.py) 中的 CAR_POSE_24 |

使用现有 PyTorch、torchvision、NumPy、Pillow、OpenCV、PyYAML、tqdm 和 filelock 环境。模型快照、第三方代码、数据、缓存和日志都不会提交。使用项目现有的 `vehicle_pose.py`、`merge_yolo_ids.py` 和 `configs/coco_sentry46.yaml`。图片、缓存和最终输出需要在同一个文件系统，以便使用硬链接和目录重命名。

## 命令

```bash
cd /root/autodl-tmp/capt/code/train_yolo/car_direction

# 只检查数据集，生成缓存清单
python run.py --prepare
python diagnostics.py

# 先验证，随后用同一套缓存处理全部图片。以下使用双模型模式
python run.py --mode pair --calibrate-only
python run.py --mode pair
python verify.py --output ../yolo_datasets/coco_car_direction_pair

# 准备好全部权重后使用完整模式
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

可用 `python -m unittest test_contract test_export test_models` 验证规则和导出。缩小图实验用 `python stress.py cfv`。相似车对照用 `python check_reference.py --source`。以上两项诊断不会改动数据集。

双模型运行结束后，可以继续复核原标签改动和大小敏感性。下面的补充测试集仅用于评估，不用于训练和校准。

```bash
python check_scale.py
python check_external.py ../yolo_datasets/车头补充12_17
python audit_changes.py --external ../yolo_datasets/车头补充12_17
python validation_report.py --external ../yolo_datasets/车头补充12_17
```

最后一条在通过独立校验的输出目录生成 `VALIDATION.md`。没有额外测试集时，可省略第二条，后两条去掉 `--external` 参数。双模型模式的 `reports/calibration_pair.json` 与 `cache/` 需要属于同一次数据准备流程。
