import os
import shutil
import random

random.seed(42)

train_dir = "data/train"
val_dir = "data/val"

# Create validation directory
os.makedirs(val_dir, exist_ok=True)

# Loop through each class
for class_name in os.listdir(train_dir):

    class_path = os.path.join(train_dir, class_name)

    if not os.path.isdir(class_path):
        continue

    images = os.listdir(class_path)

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