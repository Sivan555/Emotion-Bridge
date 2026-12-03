from pathlib import Path

DATASET_FOLDERS = ["train", "test", "validation"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
DATA_ROOT = Path(__file__).resolve().parent

for folder_name in DATASET_FOLDERS:
    folder_path = DATA_ROOT / folder_name
    if not folder_path.exists():
        print(f"Folder '{folder_path}' does not exist.")
        continue
    print(f"\n{folder_name.upper()} DATASET:")
    image_count = sum(
        1
        for file_path in folder_path.rglob("*")
        if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS
    )
    print(f"  Number of images: {image_count}")