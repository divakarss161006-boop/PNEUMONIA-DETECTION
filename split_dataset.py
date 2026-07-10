import os
import shutil
import random

source_dir = "chest_xray/train"
new_base = "dataset_new"

split_ratio = 0.15  # 15% val, 15% test
classes = ["NORMAL", "PNEUMONIA"]

for cls in classes:
    os.makedirs(os.path.join(new_base, "train", cls), exist_ok=True)
    os.makedirs(os.path.join(new_base, "val", cls), exist_ok=True)
    os.makedirs(os.path.join(new_base, "test", cls), exist_ok=True)

    images = os.listdir(os.path.join(source_dir, cls))
    random.shuffle(images)

    total = len(images)
    val_count = int(total * split_ratio)
    test_count = int(total * split_ratio)

    val_images = images[:val_count]
    test_images = images[val_count:val_count + test_count]
    train_images = images[val_count + test_count:]

    for img in train_images:
        shutil.copy(os.path.join(source_dir, cls, img),
                    os.path.join(new_base, "train", cls, img))

    for img in val_images:
        shutil.copy(os.path.join(source_dir, cls, img),
                    os.path.join(new_base, "val", cls, img))

    for img in test_images:
        shutil.copy(os.path.join(source_dir, cls, img),
                    os.path.join(new_base, "test", cls, img))

print("New dataset split completed!")
