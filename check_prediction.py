import tensorflow as tf
import numpy as np
from pathlib import Path
from PIL import Image

MODEL_PATH = "models/ai_vs_real.keras"
IMG_SIZE = 160

model = tf.keras.models.load_model(MODEL_PATH)

def predict_image(image_path):

    image = Image.open(image_path).convert("RGB")

    image = image.resize((IMG_SIZE, IMG_SIZE))

    image = np.array(image).astype("float32")

    image = (image / 127.5) - 1.0

    image = np.expand_dims(image, axis=0)

    prediction = float(
        model.predict(image, verbose=0)[0][0]
    )

    print("\nImage:", Path(image_path).name)
    print("AI probability:", round(prediction * 100, 2), "%")
    print("Real probability:", round((1-prediction) * 100, 2), "%")

    if prediction >= 0.5:
        print("Prediction: AI GENERATED")
    else:
        print("Prediction: REAL")


# Apni test images ke paths yahan add karo

images = [
    r"D:\Desktop\NEW_DESKTOP APP\small_face_dataset\ai_images\ai_images_00000.jpg",
    r"D:\Desktop\NEW_DESKTOP APP\small_face_dataset\real\real_00000.jpg"
]

for image in images:
    predict_image(image)