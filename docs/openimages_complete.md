# 补齐既有 OpenImages 图片的46类官方框

旧版 `--classes` 同时控制选图和保留哪些框，猫图中的狗、人框因此可能没有导出。新增 `--complete-labels` 模式将两者分开：以已有 YOLO 数据集定义图片集合，重新从本地完整官方 bbox CSV 读取这些图片的全部可映射目标。不新增、下载、解码或重编码图片，不使用模型伪标注，不修改原数据集。

在服务器仓库根目录执行（`--images-from` 改成你当前7类 OpenImages 的原始导出目录）：

```bash
python download_openimages.py \
  --complete-labels \
  --output datasets/openimages_animals \
  --images-from yolo_datasets/openimages_animals6_bbox \
  --yolo-output yolo_datasets/openimages_sentry46_complete
```

- `--output`：此前下载 OpenImages 的缓存目录，需要 `_metadata/boxable_classes.csv` 及本批图片所需的 `train_boxes.csv`、`validation_boxes.csv`、`test_boxes.csv`。这些必须是原始完整 bbox CSV，而非只含原7类的筛选结果；`train_human_labels.csv` 是图像级标注，不能替代 bbox CSV。
- `--images-from`：原 OpenImages YOLO 导出目录或 data.yaml。保持其中的图片集合、train/val/test。支持 `train_<16位ID>.jpg`、`validation_<ID>.jpg`、`test_<ID>.jpg` 或分集内纯16位ID文件名。合并后哈希重命名的 sentry 数据不能直接作为此参数，需使用原 OpenImages 导出。
- `--yolo-output`：新的输出目录，图片硬链接，标签重新从官方 CSV 导出。不覆盖旧目录。

此模式严格只读本地元数据；缺文件时直接报告路径，不下载，也不使用 `--max-per-class` 再次抽样。不要添加 `--classes`。没有可映射官方框的图片也保留，输出空标签，但不认为是人工确认的负样本。

## 类别映射

输出固定采用 `configs/coco_sentry46.yaml` 的完整46类 ID。不是只给 data.yaml 换名称，标签 TXT 同步按 ID 写出。

- Cat→cat=29、Dog→dog=33、Person/Man/Woman/Boy/Girl→person=0。
- Cattle→cattle=30，Zebra→horse=36，遵循现有应用分组。
- 其他动物优先使用与 animal_data 相同的 `animal_catalog.json` 和 `camping19.yaml` 中已审核的分组规则。被该规则排除或未知的类别不猜测归属。
- 显式规则在 `configs/openimages_sentry46.yaml`，可通过 `--mapping-config` 指定其他配置。`mapping` 的目标必须是46类名称；`unmapped` 填不能映射的原类别及原因。两者不能重叠。
- 通用 Car 没有方向，Traffic light 没有方向和颜色，不能直接对应业务细类；Pig 不直接当 wild_boar，人体局部框不当 person 全身框。

所有有效可映射框均保留，不应用1/8面积过滤。仅同一目标类、同坐标的官方框合并；同坐标 Bird/Eagle 保留更具体的 Eagle。不同位置的框不按 IoU 猜测删除。群体框 IsGroupOf、图绘框 IsDepiction、非法坐标排除并单独记录，遮挡和截断框保留。

## 输出和统计

- `data.yaml`：标准 YAML，固定46类，路径指向新输出。
- `REPORT.md`：各分集图片、空标签、框数量；每类补齐前后图片数、框数和差值；无法映射的类别汇总。
- `bbox_report.json`：完整分集/分类统计、原有全部类别框数量、本地标注文件信息、CSV 中完全未找到的图片清单。
- `unmapped_boxes.csv`：无法映射的每个框，包含官方分集、ImageID、源图片完整路径、原类别 MID/名称、原 xmin/ymin/xmax/ymax 和原因。
- `excluded_boxes.csv`：群体、图绘或非法框及原因。
- `mapping.csv`：本地所有官方 bbox 类别到目标名称/ID 的映射及无法映射原因，供审核。

“前框数”按原标签能映射到46类的框计数，原 Pig 等无法映射类另列在 JSON 的 original_raw_box_counts。差值表示数量变化，不保证每个差值都代表新的独立对象。

这只能补齐官方已经标出的可映射框，不保证官方本身没有漏标。建议先核对之前猫狗同图的样本：新输出应同时有29与33，人框应为0。输出已经是46类编号，后续可直接用 merge_yolo_ids 合并，不要再次整体偏移动物 ID。
