# 使用 YOLO11x 为动物图片补充人框

```bash
python label_people.py \
  --data yolo_datasets/你的动物数据集 \
  --weights weights/yolo11x.pt \
  --output yolo_datasets/animals_with_people \
  --imgsz 640 --conf 0.5 --batch 16 --device 0
```

只加载已经存在的本地权重，缺少文件会报错，不会触发 Ultralytics 自动下载。环境使用已有 PyTorch/Ultralytics 和项目基础依赖。CPU 可用 `--device cpu`。

只取模型中的 person 预测，模型 ID 按类名识别，不直接假设 person 必为0。全部原有图片、划分、类别 ID 和标签坐标文本保留，只向标签追加去重后的 person 框。图片使用硬链接，标签独立写入新目录；不修改源文件。推理失败的图片也保留原框并记录异常，不把它丢弃或改为空标签。

## 固定46类标签表

- 输出 `data.yaml` 默认使用 [coco_sentry46.yaml](../configs/coco_sentry46.yaml) 的完整46类表，`nc: 46`，person 固定为0，动物保持27–45。不需要传 `--person-id`；该兼容参数只接受0。
- 输入0–26为未使用的占位定义时，输出直接改为 person、car_head 等正式名称。是否未使用按实际标签统计，不依赖 `reserved` 字符串匹配。
- 任一实际使用的原 ID 与固定表类别含义不一致，或超出0–45，会在生成输出前报错；不会把原来的猫框直接改名为车框。需要先将源数据映射到固定46类 ID。
- 原图片、标签和源 `data.yaml` 不修改，完整类别表只写入新输出的数据集。

同类框的 IoU 达到 `--duplicate-iou`（默认0.5）时跳过该预测；原有人的框不删除，不同类别的框也不互相抑制。`--iou`（默认0.7）用于模型 NMS；`--conf`（默认0.5）是预测置信度门槛，不能理解为标注准确率。

## 产物与审核

- `data.yaml`、`images/{train,val,test}`、`labels/{train,val,test}`：原划分与全部原标签保留，新增人框进入对应标签。
- `REPORT.md`、`report.json`：每个划分及合计的原框、原人框、新增人框、最终人框、新增人框图片和预览数量。
- `preview/person/*.jpg`：仅实际新增了人框的图片，绘制所有原有框及新增框，文件名带划分前缀避免重名。最长边默认960，JPEG质量78，`--preview-size` 可调整。
- `added_people.csv`：每个实际新增人框的置信度、坐标、原图、输出标签和预览路径。
- `person_predictions.sqlite`、`people_state.json`：逐图预测缓存及参数，支持中断后原命令续跑。源标签、图片身份/大小/mtime变化时重算；不做完整图片内容哈希。

如果只有原人框或所有人预测都被去重，该图不新增预览。没有检出人时保留全部原标签，不将动物图变为空标签。新增框是伪标注，预览与 CSV 用于审核，不代表已经人工确认。

已有输出仅允许相同设置续跑；旧版本生成的目录或更换权重、参数时需使用新目录。推理或预览异常时仍保存标签、报告及错误列表，并保留 INCOMPLETE.txt；原命令重跑可重试未完成项，预览失败不会强制重新推理已缓存的图片。全部成功后才移除标记。
