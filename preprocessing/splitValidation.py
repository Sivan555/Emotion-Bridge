import os
import shutil
import random

from pathlib import Path

random.seed(42)

train_dir = "data/train"
val_dir = "data/val"

val_path = Path(val_dir)

# Check whether the validation set already contains images.
if val_path.exists() and any(
    file.is_file() for file in val_path.rglob("*")
):
    print("Validation set already exists and contains images.")
    print("Skipping split to prevent moving training images again.")
    raise SystemExit(0)

# Create validation directory
os.makedirs(val_dir, exist_ok=True)

# Loop through each class
for class_name in sorted(os.listdir(train_dir)):

    class_path = os.path.join(train_dir, class_name)

    if not os.path.isdir(class_path):
        continue

    # Get filenames in a consistent order before shuffling
    images = sorted(os.listdir(class_path))

    # Shuffle images
    random.shuffle(images)

    # Select 20% for validation
    val_count = int(len(images) * 0.20)

    val_images = images[:val_count]

    # Create validation class folder
    val_class_path = os.path.join(val_dir, class_name)
    os.makedirs(val_class_path, exist_ok=True)

    # Move images into validation folder
    for img in val_images:
        shutil.move(
            os.path.join(class_path, img),
            os.path.join(val_class_path, img)
        )

print("Training and validation split completed!")