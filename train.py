import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# =====================================
# 1. SETTINGS
# =====================================

BASE_DIR = r"D:\Desktop\NEW_DESKTOP APP\small_face_dataset"

MODEL_DIR = r"D:\Desktop\NEW_DESKTOP APP\models"
RESULT_DIR = r"D:\Desktop\NEW_DESKTOP APP\results"

IMG_SIZE = 160
BATCH_SIZE = 32
EPOCHS = 15
SEED = 42

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

tf.keras.utils.set_random_seed(SEED)

# =====================================
# 2. LOAD IMAGE PATHS
# =====================================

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

# 0 = Real, 1 = AI
labels = np.array(
    [0] * len(real_files) + [1] * len(ai_files)
)

print("Real images:", len(real_files))
print("AI images:", len(ai_files))

# =====================================
# 3. SPLIT DATASET
# =====================================

X_train, X_temp, y_train, y_temp = train_test_split(
    paths, labels,
    test_size=0.30,
    random_state=SEED,
    stratify=labels
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=SEED,
    stratify=y_temp
)

print("\nTraining:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))

# =====================================
# 4. IMAGE LOADING
# =====================================

def load_image(path, label):

    image = tf.io.read_file(path)

    image = tf.io.decode_jpeg(
        image, channels=3
    )

    image = tf.image.resize(
        image, [IMG_SIZE, IMG_SIZE]
    )

    image = tf.cast(image, tf.float32)

    return image, tf.cast(label, tf.float32)


def create_dataset(paths, labels, training=False):

    ds = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        ds = ds.shuffle(
            len(paths), seed=SEED
        )

    ds = ds.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(tf.data.AUTOTUNE)

    return ds


train_ds = create_dataset(
    X_train, y_train, True
)

val_ds = create_dataset(
    X_val, y_val
)

test_ds = create_dataset(
    X_test, y_test
)

# =====================================
# 5. CNN MODEL
# =====================================

model = tf.keras.Sequential([

    tf.keras.layers.Input(
        shape=(IMG_SIZE, IMG_SIZE, 3)
    ),

    tf.keras.layers.Rescaling(1./255),

    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.05),
    tf.keras.layers.RandomZoom(0.10),

    tf.keras.layers.Conv2D(
        32, 3, activation="relu"
    ),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(
        64, 3, activation="relu"
    ),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(
        128, 3, activation="relu"
    ),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(
        256, 3, activation="relu"
    ),
    tf.keras.layers.GlobalAveragePooling2D(),

    tf.keras.layers.Dropout(0.4),

    tf.keras.layers.Dense(
        128, activation="relu"
    ),

    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(
        1, activation="sigmoid"
    )
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =====================================
# 6. CALLBACKS
# =====================================

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    os.path.join(MODEL_DIR, "best_model.keras"),
    monitor="val_accuracy",
    save_best_only=True,
    mode="max"
)

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=4,
    restore_best_weights=True
)

# =====================================
# 7. TRAIN MODEL
# =====================================

print("\nMODEL TRAINING STARTED!\n")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[checkpoint, early_stop]
)

# Save final model
model.save(
    os.path.join(MODEL_DIR, "ai_vs_real.keras")
)

# =====================================
# 8. TEST MODEL
# =====================================

print("\nTESTING MODEL...\n")

best_model = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "best_model.keras")
)

loss, accuracy = best_model.evaluate(test_ds)

print("\nTEST ACCURACY:", accuracy * 100)
print("TEST LOSS:", loss)

# Predictions
predictions = best_model.predict(test_ds)

predicted_classes = (
    predictions.flatten() >= 0.5
).astype(int)

print("\nCLASSIFICATION REPORT:")

print(classification_report(
    y_test,
    predicted_classes,
    target_names=["Real", "AI Generated"],
    zero_division=0
))

print("CONFUSION MATRIX:")
print(confusion_matrix(y_test, predicted_classes))

# =====================================
# 9. TRAINING GRAPHS
# =====================================

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Training")
plt.plot(history.history["val_accuracy"], label="Validation")
plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Training")
plt.plot(history.history["val_loss"], label="Validation")
plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(RESULT_DIR, "training_curves.png")
)

plt.show()

print("\nTRAINING COMPLETED!")
print("Models saved in:", MODEL_DIR)
print("Graphs saved in:", RESULT_DIR)