import os
import cv2
import random

BASE = r"D:\Desktop\NEW_DESKTOP APP\AI_VS_REAL _FACE DETECTION\my_real_vs_ai_dataset\my_real_vs_ai_dataset"

OUTPUT = r"D:\Desktop\NEW_DESKTOP APP\small_face_dataset"

CLASSES = {
    "real": os.path.join(BASE, "real"),
    "ai_images": os.path.join(BASE, "ai_images")
}

LIMIT = 5000
IMG_SIZE = 160

random.seed(42)

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

for label, folder in CLASSES.items():

    output_folder = os.path.join(OUTPUT, label)
    os.makedirs(output_folder, exist_ok=True)

    files = [
        f for f in os.listdir(folder)
        if f.lower().endswith(
            (".jpg", ".jpeg", ".png", ".webp", ".bmp")
        )
    ]

    random.shuffle(files)

    saved = 0
    no_face = 0

    print(f"\nProcessing {label}...")

    for filename in files:

        if saved >= LIMIT:
            break

        path = os.path.join(folder, filename)

        image = cv2.imread(path)

        if image is None:
            continue

        gray = cv2.cvtColor(
            image, cv2.COLOR_BGR2GRAY
        )

        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(40, 40)
        )

        if len(faces) == 0:
            no_face += 1
            continue

        # Select largest detected face
        x, y, w, h = max(
            faces, key=lambda f: f[2] * f[3]
        )

        margin = int(max(w, h) * 0.20)

        x1 = max(0, x - margin)
        y1 = max(0, y - margin)
        x2 = min(image.shape[1], x + w + margin)
        y2 = min(image.shape[0], y + h + margin)

        face = image[y1:y2, x1:x2]

        if face.size == 0:
            continue

        face = cv2.resize(
            face, (IMG_SIZE, IMG_SIZE)
        )

        save_path = os.path.join(
            output_folder,
            f"{label}_{saved:05d}.jpg"
        )

        cv2.imwrite(save_path, face)

        saved += 1

        if saved % 500 == 0:
            print(f"{label}: {saved} faces saved")

    print(f"{label} total saved: {saved}")
    print(f"{label} images without detected face: {no_face}")

print("\nFACE DATASET PREPARATION COMPLETED!")