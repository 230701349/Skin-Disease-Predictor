import os
import shutil

SOURCE_DIR = r"C:\Users\Subramanian\Downloads\archive"
DEST_DIR = r"D:\ML project\dataset"

mapping = {
    "Acne": ["acne"],
    "Eczema": ["eczema", "dermatitis"],
    "Psoriasis": ["psoriasis"],
    "Ringworm": ["tinea", "fungal"],
    "Melanoma": ["melanoma"]
}

# create destination folders
for category in mapping:
    os.makedirs(os.path.join(DEST_DIR, category), exist_ok=True)

for split in ["train", "test"]:
    split_path = os.path.join(SOURCE_DIR, split)

    for root, dirs, files in os.walk(split_path):
        folder_name = root.lower()

        for category, keywords in mapping.items():
            if any(keyword in folder_name for keyword in keywords):
                for file in files:
                    if file.lower().endswith((".jpg", ".jpeg", ".png")):
                        src = os.path.join(root, file)
                        dst = os.path.join(DEST_DIR, category, file)

                        try:
                            shutil.copy(src, dst)
                        except:
                            pass

print("✅ Dataset organized from train + test!")