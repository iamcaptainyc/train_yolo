# 使用检测权重生成障碍物伪标注

`label_obstacles.py` 可使用训练了全部46类的本地 Ultralytics 权重，但始终只提取 manhole、guard_rail、traffic_cone、fire_hydrant、traffic_barrel、pothole 六类预测。输出 ID 仍为4～9，完整 names 保持46类。默认 `--label-mode append`：全部原有框完整保留，只补充去重后的六类障碍物预测，丢弃其他预测类别。输入标签始终不修改。

先将新的46类权重放到服务器，例如 `weights/best46.pt`（按实际文件名修改）。声明了46个名称不代表全部类别都经过训练，请使用你实际训练过的完整46类模型。在服务器仓库根目录执行：

```bash
python label_obstacles.py \
  --data /root/autodl-tmp/capt/code/train_yolo/yolo_datasets/coco_animals_vehicles \
  --weights weights/best46.pt \
  --output yolo_datasets/coco_obstacles_pseudo46 \
  --label-mode append \
  --imgsz 640 --conf 0.5 --batch 32 --device 0
```

依赖已有 PyTorch/Ultralytics 环境；脚本只接受已存在的本地权重，不下载模型或数据。输入可传数据集目录或 data.yaml，支持 train.txt/val.txt/test.txt 图片清单和标准 split 目录。

输入类别表必须与 `configs/coco_sentry46.yaml` 的完整46类表一致。模型类别按名称匹配到固定 ID，而非假设模型数字 ID 与目标 ID 相同。输出 person=0、car_head=1、car_tail=2、car_side=3、障碍物=4～9、bus=25、truck=26、动物=27～45；完整名称表包含未出现的类别，nc=46。

两种输出模式：

- `--label-mode replace`（必须显式指定，不用于本次补标需求）：仅保留六类障碍物预测，旧框不参与去重，也不回填未检出类别。未检出图片保留，但标签为空。表中“源框”只是对照统计，最终框数=伪框数。
- `--label-mode append`（默认）：沿用旧版补标行为，保留全部原标签，坐标文本不改写。同类预测与原框 IoU 达到 `--duplicate-iou`（默认0.5）时不追加。最终框数=保留原框+伪框。

两种模式都对预测框执行同类去重。`--iou`（默认0.7）是模型 NMS 阈值，`--conf`（默认0.5）是预测置信度门槛。这些数值不是伪标注准确率；未检出不代表图中没有障碍物。替换模式产物是障碍物专用伪标签，不能当成完整46类的全目标标注。

输出使用新目录、图片硬链接、独立标签，并沿用输入 train/val/test；输出 data.yaml 的 path 指向新目录，划分引用图片清单。不会修改原图片或原标签。硬链接要求输入与输出处于同一文件系统。

产物：

- `REPORT.md`：分集图片数、源框、保留原框、预测伪框、新增障碍物图片、去重数和46类详细统计。
- `report.json`：完整统计、设置和异常图片列表。
- `predictions.sqlite`：逐图预测缓存，用于中断恢复。
- `pseudo_state.json`：权重哈希及参数，防止混用不同实验。

中断后重跑同一命令；已完成且源图片大小/时间、文件身份及原标签未变化的图片复用预测。更改权重、标签模式、阈值或推理设置需新输出目录；旧版缓存也需新目录，避免混用旧标签。图片指纹使用文件元数据，不做完整像素语义校验。

批量推理失败会逐图重试；仍失败的图片不进入输出清单，记录在 report.json，后续重跑会重试。源标签非法、身份不匹配、硬链接或磁盘写入失败会停止，保留 INCOMPLETE.txt。完成后才输出最终 YAML 并移除标记。伪标注建议先用 visualize_yolo.py 抽查；实际 COCO 新增框数量需要在服务器完整运行后才能获得。

## 修复旧版 replace 输出，不重新推理

```bash
python label_obstacles.py --restore-originals \
  --output yolo_datasets/coco_obstacles_pseudo46
```

指定之前生成的输出目录。脚本从 pseudo_state.json 找到原始数据集，从 predictions.sqlite 读取已完成的障碍物预测；恢复全部原框、执行同类去重，重写输出标签、YAML、图片清单和统计。无需 --weights，不导入 PyTorch 或运行模型，不解码图片。输入的原始标签、图片和划分不改动，现有图片硬链接继续复用。重复执行不会叠加重复框。

修复前只检查原标签及文件元数据是否与缓存签名匹配；原图或原标签变化会在改写前停止，避免将旧预测贴到变化的输入上。没有缓存且从未成功输出的图片记录为异常，不会偷偷重新推理。修复可中断，原命令重跑；完成前保留 INCOMPLETE.txt，完成后移除。
