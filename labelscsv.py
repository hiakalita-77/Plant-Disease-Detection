# gen_labels_from_folders.py
import os, csv
BASE = r"D:\Plant diseses\balanced_dataset_split"
OUT_CSV = os.path.join(BASE, "labels.csv")
SPLITS = ["train","valid","test"]
EXTS = (".jpg",".jpeg",".png")

rows=[]
for split in SPLITS:
    folder = os.path.join(BASE, split)
    if not os.path.isdir(folder): continue
    for cls in sorted(os.listdir(folder)):
        cls_path = os.path.join(folder, cls)
        if not os.path.isdir(cls_path): continue
        for fname in sorted(os.listdir(cls_path)):
            if fname.lower().endswith(EXTS):
                rows.append([fname, cls])

# remove duplicates (keep first)
seen=set(); uniq=[]
for f,l in rows:
    if f not in seen:
        uniq.append((f,l)); seen.add(f)

with open(OUT_CSV,"w",newline="",encoding="utf-8") as f:
    w=csv.writer(f)
    w.writerow(["filename","labels"])
    for fn,lab in uniq: w.writerow([fn,lab])

print("labels.csv created at:", OUT_CSV, "rows:", len(uniq))
