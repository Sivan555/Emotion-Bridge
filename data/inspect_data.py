""" For only training and testing datasets """
"""
import os

# Main dataset directory
dataset_dir =  "data"

# Existing folders
splits = ["train", "test"]

# Image extensions
image_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp")

counts = {}

# Count images in each folder and class
for split in splits:
    split_path = os.path.join(dataset_dir, split)
    counts[split] = {}

    if not os.path.exists(split_path):
        print(f"Warning: {split} folder not found!")
        continue

    for class_name in os.listdir(split_path):
        class_path = os.path.join(split_path, class_name)

        if not os.path.isdir(class_path):
            continue

        image_count = sum(
            1 for file in os.listdir(class_path)
            if file.lower().endswith(image_extensions)
        )

        counts[split][class_name] = image_count

# Get all classes
classes = set(counts["train"].keys()) | set(counts["test"].keys())

print("\n========== DATASET DISTRIBUTION ==========\n")

for class_name in sorted(classes):
    train = counts["train"].get(class_name, 0)
    test = counts["test"].get(class_name, 0)

    total = train + test

    print(f"Class: {class_name}")
    print(f"  Training: {train} ({train/total*100:.2f}%)" if total else "  Training: 0")
    print(f"  Testing:  {test} ({test/total*100:.2f}%)" if total else "  Testing: 0")
    print(f"  Total:    {total}\n")

# Overall distribution
total_train = sum(counts["train"].values())
total_test = sum(counts["test"].values())
grand_total = total_train + total_test

print("========== OVERALL SPLIT ==========")

if grand_total > 0:
    print(f"Training: {total_train} ({total_train/grand_total*100:.2f}%)")
    print(f"Testing:  {total_test} ({total_test/grand_total*100:.2f}%)")
    print(f"Total images: {grand_total}")
else:
    print("No images found.")
"""

""" For training, testing, and validation datasets """

import os

# Main dataset directory
dataset_dir = "data"

# Dataset folders
splits = ["train", "val", "test"]

# Image extensions to count
image_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp")

# Store counts
counts = {}

for split in splits:
    split_path = os.path.join(dataset_dir, split)
    counts[split] = {}

    if not os.path.exists(split_path):
        print(f"Warning: {split} folder not found!")
        continue

    for class_name in os.listdir(split_path):
        class_path = os.path.join(split_path, class_name)

        if not os.path.isdir(class_path):
            continue

        # Count images
        image_count = sum(
            1 for file in os.listdir(class_path)
            if file.lower().endswith(image_extensions)
        )

        counts[split][class_name] = image_count

# Get all classes
classes = set()
for split in splits:
    classes.update(counts[split].keys())

# Display results
print("\n========== DATASET SPLIT ==========\n")

for class_name in sorted(classes):
    train = counts.get("train", {}).get(class_name, 0)
    val = counts.get("val", {}).get(class_name, 0)
    test = counts.get("test", {}).get(class_name, 0)

    total = train + val + test

    print(f"Class: {class_name}")
    print(f"  Training:   {train} ({train/total*100:.2f}%)" if total else "  Training: 0")
    print(f"  Validation: {val} ({val/total*100:.2f}%)" if total else "  Validation: 0")
    print(f"  Testing:    {test} ({test/total*100:.2f}%)" if total else "  Testing: 0")
    print(f"  Total:      {total}")
    print()

# Overall statistics
total_train = sum(counts["train"].values())
total_val = sum(counts["val"].values())
total_test = sum(counts["test"].values())

grand_total = total_train + total_val + total_test

print("========== OVERALL SPLIT ==========")

for name, count in [
    ("Training", total_train),
    ("Validation", total_val),
    ("Testing", total_test)
]:
    percentage = count / grand_total * 100 if grand_total else 0
    print(f"{name}: {count} ({percentage:.2f}%)")

print(f"\nTotal Images: {grand_total}")
