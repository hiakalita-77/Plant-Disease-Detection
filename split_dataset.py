import os
import shutil
import random

# Input = balanced dataset
input_dir = r"D:\Plant diseses\MergedBalancedDataset"

# Output = train/valid/test split dataset
output_dir = r"D:\Plant diseses\balanced_dataset_split"
train_dir = os.path.join(output_dir, "train")
valid_dir = os.path.join(output_dir, "valid")
test_dir = os.path.join(output_dir, "test")

# Split ratios
test_ratio = 0.25   # 25% test
valid_ratio = 0.1   # 10% of remaining train for validation

# Agar output folder exist hai to delete karke naya banao
if os.path.exists(output_dir):
    shutil.rmtree(output_dir)
os.makedirs(train_dir, exist_ok=True)
os.makedirs(valid_dir, exist_ok=True)
os.makedirs(test_dir, exist_ok=True)

# Har class ke liye split
for class_name in os.listdir(input_dir):
    class_path = os.path.join(input_dir, class_name)
    if not os.path.isdir(class_path):
        continue

    # Create class folders
    os.makedirs(os.path.join(train_dir, class_name), exist_ok=True)
    os.makedirs(os.path.join(valid_dir, class_name), exist_ok=True)
    os.makedirs(os.path.join(test_dir, class_name), exist_ok=True)

    images = os.listdir(class_path)
    random.shuffle(images)

    # Split test
    test_count = int(len(images) * test_ratio)
    test_images = images[:test_count]
    remaining_images = images[test_count:]

    # Split validation
    valid_count = int(len(remaining_images) * valid_ratio)
    valid_images = remaining_images[:valid_count]
    train_images = remaining_images[valid_count:]

    # Copy images
    for img in train_images:
        shutil.copy(os.path.join(class_path, img),
                    os.path.join(train_dir, class_name, img))
    for img in valid_images:
        shutil.copy(os.path.join(class_path, img),
                    os.path.join(valid_dir, class_name, img))
    for img in test_images:
        shutil.copy(os.path.join(class_path, img),
                    os.path.join(test_dir, class_name, img))

    print(f"✅ {class_name}: Train={len(train_images)}, Valid={len(valid_images)}, Test={len(test_images)}")

print("🎯 Dataset split complete!")
