import os

base_folder = r"D:\Plant diseses\balanced_dataset_split"
train_folder = os.path.join(base_folder, "train")
test_folder = os.path.join(base_folder, "test")

def print_class_distribution(folder):
    print(f"\nClass distribution in '{os.path.basename(folder)}':")
    classes = sorted(os.listdir(folder))
    total_images = 0
    for class_name in classes:
        class_path = os.path.join(folder, class_name)
        if os.path.isdir(class_path):
            img_files = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            count = len(img_files)
            total_images += count
            print(f"{class_name}: {count} images")
    print(f"Total images in '{os.path.basename(folder)}': {total_images}")

print_class_distribution(train_folder)
print_class_distribution(test_folder)
