# 使用 YOLO11x 为动物图片补充人框

```bash
python label_people.py \
  --data yolo_datasets/你的动物数据集 \
  --weights weights/yolo11x.pt \
  --output yolo_datasets/animals_with_people \
  --person-id 0 \
  --imgsz 640 --conf 0.5 --batch 16 --device 0
```

只加载已经存在的本地权重，缺少文件会报错，不会触发 Ultralytics 自动下载。环境使用已有 PyTorch/Ultralytics 和项目基础依赖。CPU 可用 `--device cpu`。

只取模型中的 person 预测，模型 ID 按类名识别，不直接假设 person 必为0。全部原有图片、划分、类别 ID 和标签坐标文本保留，只向标签追加去重后的 person 框。图片使用硬链接，标签独立写入新目录；不修改源文件。推理失败的图片也保留原框并记录异常，不把它丢弃或改为空标签。

## 人的目标 ID

- 原数据已经定义 person 时，默认沿用其 ID。例如完整46类中 person=0，不需要调整动物 ID。
- 没有 person 时，默认追加为原最大 ID+1，避免覆盖动物类。
- `--person-id 0` 是显式指定。若0被 bear 等原标签使用，导出前报错，不会覆盖。若0仅为未使用的定义或占位，可显式指定其为 person；不靠 reserved 字符串猜测。
- 未声明的中间 ID 会填充未使用占位名称，保证 YOLO names 连续；已有 ID 不重新编号。

同类框的 IoU 达到 `--duplicate-iou`（默认0.5）时跳过该预测；原有人的框不删除，不同类别的框也不互相抑制。`--iou`（默认0.7）用于模型 NMS；`--conf`（默认0.5）是预测置信度门槛，不能理解为标注准确率。

## 产物与审核

- `data.yaml`、`images/{train,val,test}`、`labels/{train,val,test}`：原划分与全部原标签保留，新增人框进入对应标签。
- `REPORT.md`、`report.json`：每个划分及合计的原框、原人框、新增人框、最终人框、新增人框图片和预览数量。
- `preview/person/*.jpg`：仅实际新增了人框的图片，绘制所有原有框及新增框，文件名带划分前缀避免重名。最长边默认960，JPEG质量78，`--preview-size` 可调整。
- `added_people.csv`：每个实际新增人框的置信度、坐标、原图、输出标签和预览路径。
- `person_predictions.sqlite`、`people_state.json`：逐图预测缓存及参数，支持中断后原命令续跑。源标签、图片身份/大小/mtime变化时重算；不做完整图片内容哈希。

如果只有原人框或所有人预测都被去重，该图不新增预览。没有检出人时保留全部原标签，不将动物图变为空标签。新增框是伪标注，预览与 CSV 用于审核，不代表已经人工确认。

已有输出仅允许相同设置续跑；换权重、参数或 person ID 需使用新目录。推理或预览异常时仍保存标签、报告及错误列表，并保留 INCOMPLETE.txt；原命令重跑可重试未完成项，预览失败不会强制重新推理已缓存的图片。全部成功后才移除标记。
