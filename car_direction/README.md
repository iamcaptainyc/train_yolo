# 六模型轿车方向标注

在项目根目录使用已有环境，直接运行

```bash
python car_direction/relabel_six.py
python car_direction/relabel_six.py --verify-only
```

默认从 `yolo_datasets/coco_animals_vehicles_obstacles` 读取，生成 `yolo_datasets/coco_car_direction_six_full`。程序拒绝覆盖现有目录。换数据时请同时指定 `--source` 和新的 `--output`，相对路径按执行命令的目录解析。

```bash
python car_direction/relabel_six.py \
  --source yolo_datasets/coco_animals_vehicles_obstacles \
  --output yolo_datasets/coco_six_new \
  --device cuda:0 --batch 32 --min-short-px 16
```

## 导出范围

- 按源 `data.yaml` 的完整划分逐张导出，图片硬链接，标签独立写。源数据、输出需在同一文件系统。要求 46 类 ID 和项目 `configs/coco_sentry46.yaml` 一致。
- 无轿车的图片和空标签也保留。混合图只处理 ID 1、2、3，非轿车行逐字节保留。
- 用原图像素计算轿车框短边。小于 16 像素只删框，其余框重新判向，只改 ID，坐标不变。仅剩小框的图片会成为空标签图。
- 训练用 `data.yaml`，它包含全部图片。另有排除空标签的 `data_nonempty.yaml`。核验通过才发布，目录内有 `REPORT.md`、`report.json` 和逐轿车框的 `decisions.csv`。
- `--verify-only` 只读核对源清单、硬链接、标签、方向得票和统计，沿用导出时的路径及阈值。缓存缺失时会明确报错。

## 投票和缓存

CFV、KITTI、Orient、DINOv3、Apollo 关键点和 RealCars 部件各最多一票。CFV 参考检索并入同一票。仅中网可触发部件模型的车头票，车灯不单独判向。关键点和部件证据不足时该路不投票。每个保留框必须获得至少两票一致支持，单票权重不超过总票重的一半。旧类别只用于统计变化。

`configs/six.json` 固定本版验证集拟合参数和分方向票重，不再每次拟合。缓存键包含源图路径、文件状态、标签内容、原始行号和模型版本。命中时不加载模型，缺失时只运行缺失的模型和框，每批写入 SQLite。中断后重跑同一条命令即可。批量大小以各模型配置和 `--batch` 较小值为准。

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
| CFV 参考库 | `weights/cfv/reference.pt` 和 `weights/cfv/groups.json` | 本版配套的参考特征及分组，随权重一起保留 |
| RealCars 部件 | `weights/parts/best_yolo11s_seg_realcars_800.pt` | [RealCars YOLO11s-seg 800](https://huggingface.co/datasets/liokingo/shapenet-cars-textured-renders) |

使用项目根目录的 `vehicle_pose.py`、`merge_yolo_ids.py` 和 `configs/coco_sentry46.yaml`。需 Python 3.11+、PyTorch、torchvision、Ultralytics、transformers、safetensors、NumPy、Pillow、OpenCV、PyYAML、tqdm 和 filelock。运行时仅使用本地文件。模型、参考特征、Apollo 模板和缓存不随 Git 提交。

这次 KITTI 使用 [Chaitanya89/3D-BoundingBox 公开副本](https://huggingface.co/Chaitanya89/3D-BoundingBox/tree/532c9c55ef7f5c2970014666c0e13b3d7beb5e57) 中的 `3D-BoundingBox/yolov3.weights/epoch_10.pkl`。归档内 `weights/epoch_10.pkl` 是空文件。实际参数文件为 369,102,945 字节，SHA-256 为 `0d755d5f4fcb2b10c17003ffad37bac9585a60340a7260131fd20fe72135a63b`。已核对网络结构与参考集表现，未能与作者网盘中的原文件比对。KITTI 只读取参数，输入为 BGR 图像，在 CPU 完成归一化后以连续 NCHW 张量推理。
