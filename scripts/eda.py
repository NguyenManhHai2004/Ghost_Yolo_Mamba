import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import yaml
from matplotlib.patches import Rectangle

# ================== CONFIG ==================
# Path to data.yaml (relative to project root or absolute)
import os
_PROJECT_ROOT = Path(__file__).resolve().parent.parent  # Mamba_Ghost_Eggs/
DATA_YAML = _PROJECT_ROOT / "data" / "data.yaml"
# ============================================

# ---- Font: Times New Roman ----
plt.rcParams["font.family"] = "Times New Roman"

def load_cfg(data_yaml: Path):
    with open(data_yaml, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def get_label_dirs_from_structure(data_yaml: Path):
    """
    Với cấu trúc:
        root/
          train/images, train/labels
          valid/images, valid/labels
          test/images,  test/labels
          data.yaml
    """
    root = data_yaml.parent
    label_dirs = []
    for split in ["train", "valid", "test"]:
        d = root / split / "labels"
        if d.exists():
            label_dirs.append(d)
    if not label_dirs:
        raise RuntimeError("Không tìm thấy thư mục labels nào!")
    return label_dirs

def load_yolo_labels_from_dirs(label_dirs):
    all_labels = []
    for d in label_dirs:
        for p in sorted(d.rglob("*.txt")):
            if p.stat().st_size == 0:
                continue
            arr = np.loadtxt(p, ndmin=2)
            all_labels.append(arr)
    if not all_labels:
        raise RuntimeError("Không tìm thấy file label nào")
    return np.concatenate(all_labels, axis=0)

# ======== Main ========
cfg = load_cfg(DATA_YAML)
label_dirs = get_label_dirs_from_structure(DATA_YAML)
labels = load_yolo_labels_from_dirs(label_dirs)

cls = labels[:, 0].astype(int)
x   = labels[:, 1]
y   = labels[:, 2]
w   = labels[:, 3]
h   = labels[:, 4]

names = cfg.get("names", None)
if isinstance(names, dict):
    names = [names[k] for k in sorted(names.keys(), key=int)]

num_classes = int(cls.max() + 1)

# ===== Bảng màu 10 màu “Tab10” =====
rainbow_base = [
    "#1f77b4",  # blue
   # "#ff7f0e",  # orange
   # "#2ca02c",  # green
    "#ee0f0fff",  # red
   # "#9467bd",  # purple
   # "#8c564b",  # brown
   # "#e377c2",  # pink
   # "#7f7f7f",  # gray
   # "#bcbd22",  # lime / yellow-green
   # "#17becf",  # cyan
]
class_colors = np.array([rainbow_base[i % len(rainbow_base)] for i in range(num_classes)])

fig, axs = plt.subplots(2, 2, figsize=(10, 10))

# (a) Bar chart phân bố class
ax = axs[0, 0]
counts = np.bincount(cls, minlength=num_classes)
x_pos = np.arange(num_classes)

ax.bar(x_pos, counts,
       color=class_colors,
       edgecolor="black")

ax.set_xticks(x_pos)
if names and len(names) >= num_classes:
    ax.set_xticklabels(names, rotation=45, ha="right")
else:
    ax.set_xticklabels([str(i) for i in range(num_classes)], rotation=45, ha="right")
ax.set_ylabel("Number of instances")
ax.set_title("(a) Instance Counts per Category")

# (b) Chồng bounding boxes – màu theo class
ax = axs[0, 1]
for ci, xi, yi, wi, hi in labels:
    col = class_colors[int(ci)]
    x1 = xi - wi / 2
    y1 = yi - hi / 2
    rect = Rectangle(
        (x1, y1), wi, hi,
        linewidth=0.5,
        edgecolor=col,
        facecolor="none",
        alpha=0.4,
    )
    ax.add_patch(rect)

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_aspect("equal")
ax.set_xticks([])
ax.set_yticks([])
ax.set_title("(b) Distribution of Annotation Boxes")

# (c) Scatter tâm box – mỗi class 1 màu
ax = axs[1, 0]
ax.scatter(x, y,
           s=8,
           c=class_colors[cls],
           alpha=0.6)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel("x_center (normalized)")
ax.set_ylabel("y_center (normalized)")
ax.set_title("(c) Box Centroid Distribution")

# (d) Scatter width vs height – mỗi class 1 màu
ax = axs[1, 1]
ax.scatter(w, h,
           s=8,
           c=class_colors[cls],
           alpha=0.6)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel("width (normalized)")
ax.set_ylabel("height (normalized)")
ax.set_title("(d) Box Aspect Ratio")

plt.tight_layout()
out_path = _PROJECT_ROOT / "assets" / "eda_eggs_4plots.png"
plt.savefig(out_path, dpi=300, bbox_inches="tight")
plt.show()

print(f"[INFO] EDA plot saved to: {out_path}")
