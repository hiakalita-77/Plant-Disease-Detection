import os
import cv2
import random
import numpy as np
from PIL import Image

# -------------------------
# User parameters
# -------------------------
pv_dir = r"D:\Plant diseses\plantvillage"
pd_dir = r"D:\Plant diseses\plantdoc"
output_dir = r"D:\Plant diseses\MergedBalancedDataset"

TARGET_PER_CLASS = 1200
PV_TARGET = 950
PD_TARGET = 250
IMG_SIZE = 256

random.seed(42)
np.random.seed(42)
os.makedirs(output_dir, exist_ok=True)

# -------------------------
# Safe image read
# -------------------------
def safe_read_image(path):
    if not os.path.exists(path):
        return None
    img = cv2.imread(path)
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# -------------------------
# Augmentation functions
# -------------------------
def random_flip(img):
    if random.random() > 0.5: img = cv2.flip(img, 1)
    if random.random() > 0.5: img = cv2.flip(img, 0)
    return img

def random_rotate(img):
    angle = random.uniform(-25, 25)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)

def random_brightness(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    factor = random.uniform(0.8, 1.2)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

def random_zoom(img):
    h, w = img.shape[:2]
    scale = random.uniform(0.8, 1.2)
    nh, nw = int(h*scale), int(w*scale)
    img_resized = cv2.resize(img, (nw, nh))
    if scale >= 1.0:
        startx, starty = (nw - w)//2, (nh - h)//2
        return img_resized[starty:starty+h, startx:startx+w]
    else:
        out = np.zeros((h, w, 3), dtype=np.uint8)
        startx, starty = (w - nw)//2, (h - nh)//2
        out[starty:starty+nh, startx:startx+nw] = img_resized
        return out

def random_shift(img):
    h, w = img.shape[:2]
    tx = int(random.uniform(-0.1*w, 0.1*w))
    ty = int(random.uniform(-0.1*h, 0.1*h))
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)

def random_blur(img):
    if random.random() < 0.2:
        return cv2.GaussianBlur(img, (3, 3), 0)
    return img

def augment(img):
    img = random_flip(img)
    if random.random() < 0.7: img = random_rotate(img)
    if random.random() < 0.7: img = random_brightness(img)
    if random.random() < 0.5: img = random_zoom(img)
    if random.random() < 0.5: img = random_shift(img)
    img = random_blur(img)
    return img

# -------------------------
# Helper
# -------------------------
def list_images(folder):
    if not os.path.isdir(folder): return []
    exts = {'.jpg', '.jpeg', '.JPG', '.png', '.bmp'}
    return [f for f in sorted(os.listdir(folder)) if os.path.splitext(f)[1] in exts]

# -------------------------
# Classes
# -------------------------
classes = set()
if os.path.isdir(pv_dir):
    classes.update([d for d in os.listdir(pv_dir) if os.path.isdir(os.path.join(pv_dir, d))])
if os.path.isdir(pd_dir):
    classes.update([d for d in os.listdir(pd_dir) if os.path.isdir(os.path.join(pd_dir, d))])
classes = sorted(classes)
print(f"✅ Found {len(classes)} classes: {classes}")

# -------------------------
# Main loop
# -------------------------
for cls in classes:
    pv_folder = os.path.join(pv_dir, cls)
    pd_folder = os.path.join(pd_dir, cls)
    out_folder = os.path.join(output_dir, cls)
    os.makedirs(out_folder, exist_ok=True)

    pv_list = list_images(pv_folder)
    pd_list = list_images(pd_folder)
    random.shuffle(pv_list)
    random.shuffle(pd_list)

    # ------------------ PD processing ------------------
    pd_selected = []
    pd_count_orig = 0
    pd_count_aug = 0

    if len(pd_list) >= PD_TARGET:
        pd_selected = random.sample(pd_list, PD_TARGET)
        pd_count_orig = PD_TARGET
    else:
        pd_selected = pd_list.copy()
        pd_count_orig = len(pd_list)
        needed = PD_TARGET - len(pd_list)
        idx = 0
        while needed > 0 and len(pd_list) > 0:
            fname = pd_list[idx % len(pd_list)]
            idx += 1
            img = safe_read_image(os.path.join(pd_folder, fname))
            if img is None: continue
            img_aug = augment(cv2.resize(img, (IMG_SIZE, IMG_SIZE)))
            save_name = f"pd_aug_{idx}_{os.path.splitext(fname)[0]}.png"
            Image.fromarray(img_aug).save(os.path.join(out_folder, save_name))
            pd_selected.append(save_name)
            pd_count_aug += 1
            needed -= 1

    # Copy original PD images
    for fname in pd_selected:
        if fname.startswith("pd_aug_"): continue
        img = safe_read_image(os.path.join(pd_folder, fname))
        if img is None: continue
        img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        Image.fromarray(img_resized).save(os.path.join(out_folder, fname))

    # ------------------ PV processing ------------------
    pv_list = [f for f in pv_list if f not in pd_selected]  # exclude used images
    pv_selected = []
    pv_count_aug = 0
    idx = 0
    while len(pv_selected) < PV_TARGET:
        if len(pv_list) == 0:
            break
        fname = pv_list[idx % len(pv_list)]
        idx += 1
        img = safe_read_image(os.path.join(pv_folder, fname))
        if img is None: continue
        if len(pv_selected) < len(pv_list):
            # copy original
            save_name = f"{fname}"
            img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            Image.fromarray(img_resized).save(os.path.join(out_folder, save_name))
        else:
            # augment to reach PV_TARGET
            img_aug = augment(cv2.resize(img, (IMG_SIZE, IMG_SIZE)))
            save_name = f"pv_aug_{idx}_{os.path.splitext(fname)[0]}.png"
            Image.fromarray(img_aug).save(os.path.join(out_folder, save_name))
            pv_count_aug += 1
        pv_selected.append(save_name)

    # ------------------ Logging ------------------
    total_count = len(os.listdir(out_folder))
    print(f"\n✅ Class '{cls}' summary:")
    print(f"  PD original: {pd_count_orig}")
    print(f"  PD augmented: {pd_count_aug}")
    print(f"  PV original: {len(pv_list)}")
    print(f"  PV augmented: {pv_count_aug}")
    print(f"  Total images: {total_count} (target {TARGET_PER_CLASS})")
