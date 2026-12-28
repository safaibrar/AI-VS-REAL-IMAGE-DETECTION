import os

BASE_DIR = r"D:\Desktop\NEW_DESKTOP APP\AI_VS_REAL _FACE DETECTION\my_real_vs_ai_dataset\my_real_vs_ai_dataset"

folders = {
    "REAL": os.path.join(BASE_DIR, "real"),
    "AI GENERATED": os.path.join(BASE_DIR, "ai_images")
}

extensions = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

for name, folder in folders.items():
    images = [
        f for f in os.listdir(folder)
        if f.lower().endswith(extensions)
    ]

    print(f"{name}: {len(images):,} images")

print("\nDataset verification completed!")