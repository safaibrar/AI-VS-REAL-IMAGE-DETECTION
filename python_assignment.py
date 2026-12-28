
import tensorflow as tf
import matplotlib.pyplot as plt
import csv

from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam, SGD, RMSprop

# =====================================
# 1. LOAD SMALL DATASET
# =====================================

PATH = "small_face_dataset"

train = tf.keras.utils.image_dataset_from_directory(
    PATH,
    image_size=(96, 96),
    batch_size=16,
    validation_split=0.2,
    subset="training",
    seed=42,
    label_mode="binary"
)

val = tf.keras.utils.image_dataset_from_directory(
    PATH,
    image_size=(96, 96),
    batch_size=16,
    validation_split=0.2,
    subset="validation",
    seed=42,
    label_mode="binary"
)

print("Classes:", train.class_names)

# Small dataset for quick experiments
train = train.take(20).cache().prefetch(tf.data.AUTOTUNE)
val = val.take(5).cache().prefetch(tf.data.AUTOTUNE)

# =====================================
# 2. OPTIMIZERS
# =====================================

optimizers = {
    "Adam": lambda: Adam(learning_rate=0.001),
    "SGD": lambda: SGD(learning_rate=0.01),
    "RMSprop": lambda: RMSprop(learning_rate=0.001)
}

# =====================================
# 3. ACTIVATION FUNCTIONS
# =====================================

activations = ["relu", "elu", "tanh"]

results = []

plt.figure(figsize=(15, 12))

plot_no = 1

# =====================================
# 4. TRAIN 9 DIFFERENT MODELS
# =====================================

for opt_name, make_optimizer in optimizers.items():

    for activation in activations:

        print("\nTraining:", opt_name, "+", activation)

        # Create a fresh model
        model = models.Sequential([

            layers.Input(shape=(96, 96, 3)),

            layers.Rescaling(1./255),

            layers.Conv2D(
                16, (3, 3),
                activation=activation
            ),

            layers.MaxPooling2D(),

            layers.Conv2D(
                32, (3, 3),
                activation=activation
            ),

            layers.MaxPooling2D(),

            layers.Flatten(),

            layers.Dense(
                32,
                activation=activation
            ),

            layers.Dense(
                1,
                activation="sigmoid"
            )
        ])

        # Compile with a fresh optimizer
        model.compile(
            optimizer=make_optimizer(),
            loss="binary_crossentropy",
            metrics=["accuracy"]
        )

        # Train model
        history = model.fit(
            train,
            validation_data=val,
            epochs=5,
            verbose=1
        )

        # Save comparison results
        accuracy = history.history["val_accuracy"][-1] * 100
        loss = history.history["val_loss"][-1]

        results.append([
            opt_name,
            activation,
            round(accuracy, 2),
            round(loss, 4)
        ])

        # Plot loss curves
        plt.subplot(3, 3, plot_no)

        plt.plot(
            history.history["loss"],
            label="Training Loss"
        )

        plt.plot(
            history.history["val_loss"],
            label="Validation Loss"
        )

        plt.title(opt_name + " + " + activation)
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend(fontsize=7)

        plot_no += 1

# =====================================
# 5. SAVE RESULTS CSV
# =====================================

with open(
    "comparison_results.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Optimizer",
        "Activation",
        "Validation Accuracy (%)",
        "Validation Loss"
    ])

    writer.writerows(results)

# =====================================
# 6. SAVE LOSS CURVES
# =====================================

plt.tight_layout()
plt.savefig("loss_curves.png")
plt.show()

# =====================================
# 7. DISPLAY FINAL COMPARISON
# =====================================

print("\n========== FINAL RESULTS ==========")

print(
    "Optimizer | Activation | Accuracy | Loss"
)

for result in results:
    print(
        result[0], "|",
        result[1], "|",
        result[2], "% |",
        result[3]
    )

print("\nAll 9 experiments completed!")
print("Saved: comparison_results.csv")
print("Saved: loss_curves.png")
