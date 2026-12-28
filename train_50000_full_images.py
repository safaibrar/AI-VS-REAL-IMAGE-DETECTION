
import os
import csv
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import (
    Input,
    GlobalAveragePooling2D,
    Dense,
    Dropout,
    Rescaling
)
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau
)

# ============================================
# 1. SETTINGS
# ============================================

BASE_DIR = (
    r"D:\Desktop\AI_VS_REAL _FACE DETECTION"
    r"\my_real_vs_ai_dataset\my_real_vs_ai_dataset"
)

REAL_DIR = os.path.join(BASE_DIR, "real")
AI_DIR = os.path.join(BASE_DIR, "ai_images")

MODEL_DIR = r"D:\Desktop\NEW_DESKTOP APP\models"
RESULT_DIR = r"D:\Desktop\NEW_DESKTOP APP\results"

MAX_IMAGES_PER_CLASS = 25000

IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 4
SEED = 42

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

tf.keras.utils.set_random_seed(SEED)

try:
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
except RuntimeError:
    pass

print("\nAI VS REAL - 50,000 FULL IMAGE TRAINING")
print("=" * 45)

# ============================================
# 2. CHECK DATASET PATHS
# ============================================

if not os.path.isdir(REAL_DIR):
    raise FileNotFoundError(
        f"REAL folder not found: {REAL_DIR}"
    )

if not os.path.isdir(AI_DIR):
    raise FileNotFoundError(
        f"AI folder not found: {AI_DIR}"
    )

extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# ============================================
# 3. GET IMAGE FILES
# ============================================

print("\nReading image filenames...")

real_files = sorted([
    os.path.join(REAL_DIR, f)
    for f in os.listdir(REAL_DIR)
    if f.lower().endswith(extensions)
])

ai_files = sorted([
    os.path.join(AI_DIR, f)
    for f in os.listdir(AI_DIR)
    if f.lower().endswith(extensions)
])

print("Available REAL images:", len(real_files))
print("Available AI images:", len(ai_files))

if len(real_files) < MAX_IMAGES_PER_CLASS:
    raise ValueError(
        "REAL folder has fewer than 25,000 images."
    )

if len(ai_files) < MAX_IMAGES_PER_CLASS:
    raise ValueError(
        "AI folder has fewer than 25,000 images."
    )

# Select 25,000 images from each class
real_files = real_files[:MAX_IMAGES_PER_CLASS]
ai_files = ai_files[:MAX_IMAGES_PER_CLASS]

print("\nSelected REAL:", len(real_files))
print("Selected AI:", len(ai_files))
print("TOTAL:", len(real_files) + len(ai_files))

# ============================================
# 4. CREATE LABELS
# ============================================

# 0 = REAL
# 1 = AI GENERATED

paths = np.array(real_files + ai_files)

labels = np.array(
    [0] * len(real_files) +
    [1] * len(ai_files),
    dtype=np.int32
)

# ============================================
# 5. SPLIT DATASET
# ============================================

print("\nSplitting dataset...")

X_train, X_temp, y_train, y_temp = train_test_split(
    paths,
    labels,
    test_size=0.30,
    random_state=SEED,
    stratify=labels
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=SEED,
    stratify=y_temp
)

print("\nDataset split:")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))

# ============================================
# 6. IMAGE LOADING
# ============================================

def load_image(path, label):

    image_bytes = tf.io.read_file(path)

    image = tf.io.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    # Resize entire image, no face crop
    image = tf.image.resize(
        image,
        [IMG_SIZE, IMG_SIZE]
    )

    image = tf.cast(image, tf.float32)

    return image, label


def create_dataset(paths, labels, training=False):

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=4
    )

    if training:
        dataset = dataset.shuffle(
            5000,
            seed=SEED
        )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(2)

    return dataset


print("\nPreparing image datasets...")

train_ds = create_dataset(
    X_train, y_train, training=True
)

val_ds = create_dataset(
    X_val, y_val
)

test_ds = create_dataset(
    X_test, y_test
)

# ============================================
# 7. DATA AUGMENTATION
# ============================================

augmentation = tf.keras.Sequential([

    tf.keras.layers.RandomFlip("horizontal"),

    tf.keras.layers.RandomRotation(0.03),

    tf.keras.layers.RandomContrast(0.08),

], name="augmentation")

# ============================================
# 8. BUILD MOBILENETV2
# ============================================

print("\nLoading MobileNetV2...")

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# Freeze pretrained layers for faster training
base_model.trainable = False

inputs = Input(
    shape=(IMG_SIZE, IMG_SIZE, 3)
)

x = augmentation(inputs)

# Convert 0-255 to -1 to +1
x = Rescaling(
    scale=1.0 / 127.5,
    offset=-1
)(x)

x = base_model(
    x,
    training=False
)

x = GlobalAveragePooling2D()(x)

x = Dropout(0.30)(x)

x = Dense(
    128,
    activation="relu"
)(x)

x = Dropout(0.25)(x)

outputs = Dense(
    1,
    activation="sigmoid"
)(x)

model = Model(
    inputs,
    outputs
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0005
    ),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.AUC(name="auc")
    ]
)

model.summary()

# ============================================
# 9. CALLBACKS
# ============================================

best_model_path = os.path.join(
    MODEL_DIR,
    "full_50000_best.keras"
)

callbacks = [

    ModelCheckpoint(
        best_model_path,
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True,
        verbose=1
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=1,
        min_lr=0.00001,
        verbose=1
    )
]

# ============================================
# 10. TRAIN MODEL
# ============================================

print("\nStarting training...")
print("Using 50,000 FULL images.")
print("No face detection.")
print("No face cropping.")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

# ============================================
# 11. LOAD BEST MODEL
# ============================================

print("\nLoading best checkpoint...")

best_model = tf.keras.models.load_model(
    best_model_path
)

final_model_path = os.path.join(
    MODEL_DIR,
    "full_50000_model.keras"
)

best_model.save(final_model_path)

print("Saved model:", final_model_path)

# ============================================
# 12. TEST MODEL
# ============================================

print("\nEvaluating test dataset...")

test_loss, test_accuracy, test_auc = best_model.evaluate(
    test_ds,
    verbose=1
)

probabilities = best_model.predict(
    test_ds,
    verbose=1
).flatten()

predicted_classes = (
    probabilities >= 0.5
).astype(int)

print("\nCLASSIFICATION REPORT")

report = classification_report(
    y_test,
    predicted_classes,
    labels=[0, 1],
    target_names=["REAL", "AI GENERATED"],
    zero_division=0
)

print(report)

cm = confusion_matrix(
    y_test,
    predicted_classes,
    labels=[0, 1]
)

print("\nCONFUSION MATRIX")
print(cm)

print("\nFINAL TEST RESULTS")
print("Accuracy:", round(test_accuracy * 100, 2), "%")
print("AUC:", round(test_auc, 4))
print("Loss:", round(test_loss, 4))

# ============================================
# 13. SAVE RESULTS
# ============================================

with open(
    os.path.join(
        RESULT_DIR,
        "full_50000_results.txt"
    ),
    "w"
) as file:

    file.write("50,000 FULL IMAGE TRAINING RESULTS\n")
    file.write("=" * 40 + "\n")
    file.write(f"Accuracy: {test_accuracy * 100:.2f}%\n")
    file.write(f"AUC: {test_auc:.4f}\n")
    file.write(f"Loss: {test_loss:.4f}\n\n")
    file.write(report)
    file.write("\nConfusion Matrix:\n")
    file.write(str(cm))

np.savetxt(
    os.path.join(
        RESULT_DIR,
        "full_50000_confusion_matrix.csv"
    ),
    cm,
    delimiter=",",
    fmt="%d"
)

# ============================================
# 14. ACCURACY GRAPH
# ============================================

plt.figure(figsize=(9, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("50,000 Full Images - Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()

plt.savefig(
    os.path.join(
        RESULT_DIR,
        "full_50000_accuracy.png"
    )
)

plt.close()

# ============================================
# 15. LOSS GRAPH
# ============================================

plt.figure(figsize=(9, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("50,000 Full Images - Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()

plt.savefig(
    os.path.join(
        RESULT_DIR,
        "full_50000_loss.png"
    )
)

plt.close()

print("\n====================================")
print("50,000 IMAGE TRAINING COMPLETED!")
print("Model:", final_model_path)
print("Results:", RESULT_DIR)
print("====================================")
