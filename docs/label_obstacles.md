# 为 COCO 人车动物数据补充障碍物伪标注

`label_obstacles.py` 使用本地 Ultralytics 检测权重，只补充 manhole、guard_rail、traffic_cone、fire_hydrant、traffic_barrel、pothole 六类。`obstacle46_best.pt` 的说明文档指出仅训练了 ID 4～9，因此不会使用它预测的人、车或动物类别。

先将本地权重放到服务器 `weights/obstacle46_best.pt`。在服务器仓库根目录执行：

```bash
python label_obstacles.py \
  --data /root/autodl-tmp/capt/code/train_yolo/yolo_datasets/coco_animals_vehicles \
  --weights weights/obstacle46_best.pt \
  --output yolo_datasets/coco_animals_vehicles_obstacles \
  --imgsz 640 --conf 0.5 --batch 32 --device 0
```

依赖已有 PyTorch/Ultralytics 环境；脚本只接受已存在的本地权重，不下载模型或数据。输入可传数据集目录或 data.yaml，支持 train.txt/val.txt/test.txt 图片清单和标准 split 目录。

输入类别表必须与 `configs/coco_sentry46.yaml` 的完整46类表一致。模型类别按名称匹配到固定 ID，而非假设模型数字 ID 与目标 ID 相同。输出 person=0、car_head=1、car_tail=2、car_side=3、障碍物=4～9、bus=25、truck=26、动物=27～45；完整名称表包含未出现的类别，nc=46。

原始标签全部保留，坐标文本不改写。预测与已有同类框 IoU 达到 `--duplicate-iou`（默认0.5）时不追加；不同类别之间不互相抑制。新增预测之间也执行同类去重。`--iou`（默认0.7）是模型 NMS 阈值，`--conf`（默认0.5）是预测置信度门槛；这些参数不表示伪标注准确率。图中未检出障碍物仍保留原有标签和图片，空标签仅代表没有保留下来的标注。

输出使用新目录、图片硬链接、独立标签，并沿用输入 train/val/test；输出 data.yaml 的 path 指向新目录，划分引用图片清单。不会修改原图片或原标签。硬链接要求输入与输出处于同一文件系统。

产物：

- `REPORT.md`：分集图片数、原框、新增框、新增障碍物图片、去重数和46类详细统计。
- `report.json`：完整统计、设置和异常图片列表。
- `predictions.sqlite`：逐图预测缓存，用于中断恢复。
- `pseudo_state.json`：权重哈希及参数，防止混用不同实验。

中断后重跑同一命令；已完成且源图片大小/时间、文件身份及原标签未变化的图片复用预测。更改权重、阈值或推理设置需新输出目录。图片指纹使用文件元数据，不做完整像素语义校验。

批量推理失败会逐图重试；仍失败的图片不进入输出清单，记录在 report.json，后续重跑会重试。源标签非法、身份不匹配、硬链接或磁盘写入失败会停止，保留 INCOMPLETE.txt。完成后才输出最终 YAML 并移除标记。伪标注建议先用 visualize_yolo.py 抽查；实际 COCO 新增框数量需要在服务器完整运行后才能获得。
