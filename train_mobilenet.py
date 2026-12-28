import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau
)

# ==========================================
# 1. SETTINGS
# ==========================================

BASE_DIR = r"D:\Desktop\NEW_DESKTOP APP\small_face_dataset"

MODEL_DIR = r"D:\Desktop\NEW_DESKTOP APP\models"
RESULT_DIR = r"D:\Desktop\NEW_DESKTOP APP\results"

IMG_SIZE = 160
BATCH_SIZE = 16
EPOCHS_PHASE1 = 10
EPOCHS_PHASE2 = 10

SEED = 42

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

tf.keras.utils.set_random_seed(SEED)

# ==========================================
# 2. LOAD DATASET
# ==========================================

real_dir = os.path.join(BASE_DIR, "real")
ai_dir = os.path.join(BASE_DIR, "ai_images")

real_files = [
    os.path.join(real_dir, f)
    for f in os.listdir(real_dir)
    if f.lower().endswith(".jpg")
]

ai_files = [
    os.path.join(ai_dir, f)
    for f in os.listdir(ai_dir)
    if f.lower().endswith(".jpg")
]

paths = np.array(real_files + ai_files)

# 0 = Real
# 1 = AI Generated

labels = np.array(
    [0] * len(real_files) + [1] * len(ai_files)
)

print("REAL IMAGES:", len(real_files))
print("AI IMAGES:", len(ai_files))
print("TOTAL IMAGES:", len(paths))

# ==========================================
# 3. SPLIT DATASET
# ==========================================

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

print("\nTRAINING:", len(X_train))
print("VALIDATION:", len(X_val))
print("TESTING:", len(X_test))

# ==========================================
# 4. IMAGE LOADING
# ==========================================

def load_image(path, label):

    image = tf.io.read_file(path)

    image = tf.io.decode_jpeg(
        image,
        channels=3
    )

    image = tf.image.resize(
        image,
        [IMG_SIZE, IMG_SIZE]
    )

    image = tf.cast(image, tf.float32)

    return image, tf.cast(label, tf.float32)


def create_dataset(paths, labels, training=False):

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        dataset = dataset.shuffle(
            len(paths),
            seed=SEED
        )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return dataset


train_ds = create_dataset(
    X_train, y_train, True
)

val_ds = create_dataset(
    X_val, y_val
)

test_ds = create_dataset(
    X_test, y_test
)

# ==========================================
# 5. DATA AUGMENTATION
# ==========================================

augmentation = tf.keras.Sequential([

    tf.keras.layers.RandomFlip("horizontal"),

    tf.keras.layers.RandomRotation(0.04),

    tf.keras.layers.RandomZoom(0.08),

    tf.keras.layers.RandomContrast(0.10)

], name="data_augmentation")

# ==========================================
# 6. MOBILE NET V2 BASE MODEL
# ==========================================

print("\nLoading MobileNetV2 pretrained weights...")

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

base_model.trainable = False

# ==========================================
# 7. BUILD CLASSIFICATION MODEL
# ==========================================

inputs = tf.keras.Input(
    shape=(IMG_SIZE, IMG_SIZE, 3)
)

x = augmentation(inputs)

# MobileNetV2 preprocessing: [0,255] to [-1,1]
x = preprocess_input(x)

x = base_model(
    x,
    training=False
)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dropout(0.35)(x)

x = tf.keras.layers.Dense(
    128,
    activation="relu"
)(x)

x = tf.keras.layers.Dropout(0.30)(x)

outputs = tf.keras.layers.Dense(
    1,
    activation="sigmoid"
)(x)

model = tf.keras.Model(
    inputs,
    outputs
)

# ==========================================
# 8. COMPILE MODEL
# ==========================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ==========================================
# 9. CALLBACKS
# ==========================================

best_path = os.path.join(
    MODEL_DIR,
    "mobilenet_best.keras"
)

checkpoint = ModelCheckpoint(
    best_path,
    monitor="val_loss",
    save_best_only=True,
    mode="min",
    verbose=1
)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=4,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    min_lr=1e-7,
    verbose=1
)

callbacks = [
    checkpoint,
    early_stop,
    reduce_lr
]

# ==========================================
# 10. PHASE 1: FEATURE EXTRACTION
# ==========================================

print("\n================================")
print("PHASE 1: FEATURE EXTRACTION")
print("================================")

history1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_PHASE1,
    callbacks=callbacks
)

# ==========================================
# 11. PHASE 2: FINE TUNING
# ==========================================

print("\n================================")
print("PHASE 2: FINE TUNING")
print("================================")

base_model.trainable = True

# Freeze earlier layers.
# Fine-tune only the last 30 layers.

for layer in base_model.layers[:-30]:
    layer.trainable = False

# Keep Batch Normalization layers frozen.
for layer in base_model.layers:
    if isinstance(
        layer,
        tf.keras.layers.BatchNormalization
    ):
        layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.00001
    ),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

history2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_PHASE2,
    callbacks=callbacks
)

# ==========================================
# 12. LOAD BEST MODEL
# ==========================================

print("\nLoading best saved model...")

best_model = tf.keras.models.load_model(
    best_path
)

final_model_path = os.path.join(
    MODEL_DIR,
    "ai_vs_real.keras"
)

best_model.save(final_model_path)

# ==========================================
# 13. FINAL TESTING
# ==========================================

print("\n================================")
print("FINAL MODEL TESTING")
print("================================")

test_loss, test_accuracy = best_model.evaluate(
    test_ds,
    verbose=1
)

print("\nTEST ACCURACY:", round(test_accuracy * 100, 2), "%")
print("TEST LOSS:", round(test_loss, 4))

# ==========================================
# 14. CLASSIFICATION REPORT
# ==========================================

predictions = best_model.predict(test_ds)

predicted_classes = (
    predictions.flatten() >= 0.5
).astype(int)

print("\nCLASSIFICATION REPORT")

print(classification_report(
    y_test,
    predicted_classes,
    target_names=["Real", "AI Generated"],
    zero_division=0
))

# ==========================================
# 15. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    predicted_classes
)

print("\nCONFUSION MATRIX:")
print(cm)

plt.figure(figsize=(6, 5))

plt.imshow(cm, cmap="Blues")

plt.title("MobileNetV2 Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.xticks([0, 1], ["Real", "AI"])
plt.yticks([0, 1], ["Real", "AI"])

for i in range(2):
    for j in range(2):
        plt.text(
            j, i, str(cm[i, j]),
            ha="center",
            va="center"
        )

plt.colorbar()
plt.tight_layout()

plt.savefig(
    os.path.join(RESULT_DIR, "confusion_matrix.png")
)

plt.close()

# ==========================================
# 16. TRAINING GRAPHS
# ==========================================

acc = (
    history1.history["accuracy"]
    + history2.history["accuracy"]
)

val_acc = (
    history1.history["val_accuracy"]
    + history2.history["val_accuracy"]
)

loss = (
    history1.history["loss"]
    + history2.history["loss"]
)

val_loss = (
    history1.history["val_loss"]
    + history2.history["val_loss"]
)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)

plt.plot(acc, label="Training Accuracy")
plt.plot(val_acc, label="Validation Accuracy")

plt.title("MobileNetV2 Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)

plt.plot(loss, label="Training Loss")
plt.plot(val_loss, label="Validation Loss")

plt.title("MobileNetV2 Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(RESULT_DIR, "mobilenet_training_curves.png")
)

plt.show()

print("\n================================")
print("TRAINING COMPLETED SUCCESSFULLY!")
print("================================")

print("MODEL:", final_model_path)
print("RESULTS:", RESULT_DIR)