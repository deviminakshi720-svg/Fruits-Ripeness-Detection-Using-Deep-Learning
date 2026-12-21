import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_DIR = r"C:\CV_Project"
SAVE_DIR = os.path.join(PROJECT_DIR, "saved_model")

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10
SEED = 42

os.makedirs(SAVE_DIR, exist_ok=True)
tf.keras.utils.set_random_seed(SEED)

print("Searching for dataset...")

# ==================================================
# 2. AUTOMATICALLY FIND DATASET
# ==================================================

DATASET_DIR = None

# Search for a folder containing train, valid and test
for root, dirs, files in os.walk(PROJECT_DIR):
    # Do not search inside saved model or virtual environments
    dirs[:] = [
        d for d in dirs
        if d not in {"saved_model", ".venv", "venv", "__pycache__"}
    ]

    if {"train", "valid", "test"}.issubset(set(dirs)):
        DATASET_DIR = root
        break

if DATASET_DIR is None:
    raise FileNotFoundError(
        "\nDATASET NOT FOUND!\n"
        "Extract your dataset inside C:\\CV_Project.\n"
        "It must contain train, valid and test folders.\n"
        "Each folder must contain the fruit class folders."
    )

TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VALID_DIR = os.path.join(DATASET_DIR, "valid")
TEST_DIR = os.path.join(DATASET_DIR, "test")

print("\nDataset found successfully!")
print("Dataset location:", DATASET_DIR)
print("Training folder:", TRAIN_DIR)
print("Validation folder:", VALID_DIR)
print("Testing folder:", TEST_DIR)

# ==================================================
# 3. CHECK CLASS FOLDERS
# ==================================================

expected_classes = {"unripe", "ripe", "rotten", "overripe"}

for folder in [TRAIN_DIR, VALID_DIR, TEST_DIR]:
    found_classes = {
        name.lower()
        for name in os.listdir(folder)
        if os.path.isdir(os.path.join(folder, name))
    }

    if found_classes != expected_classes:
        raise ValueError(
            f"\nIncorrect class folders in: {folder}\n"
            f"Expected: {expected_classes}\n"
            f"Found: {found_classes}\n"
            "Check your dataset folder names."
        )

# ==================================================
# 4. LOAD DATASET
# ==================================================

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=True,
    seed=SEED
)

class_names = train_ds.class_names
print("\nClasses:", class_names)

valid_ds = tf.keras.utils.image_dataset_from_directory(
    VALID_DIR,
    class_names=class_names,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    class_names=class_names,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

# Save class names
with open(os.path.join(SAVE_DIR, "class_names.json"), "w") as f:
    json.dump(class_names, f, indent=4)

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
valid_ds = valid_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)

print("\nDataset loaded successfully!")

# ==================================================
# 5. DATA AUGMENTATION
# ==================================================

augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.1)
], name="data_augmentation")

# ==================================================
# 6. BUILD MOBILENETV2 MODEL
# ==================================================

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

inputs = tf.keras.Input(shape=(224, 224, 3))

x = augmentation(inputs)

# Scale pixel values from [0, 255] to [-1, 1]
x = tf.keras.layers.Rescaling(
    scale=1.0 / 127.5,
    offset=-1
)(x)

x = base_model(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.3)(x)

outputs = tf.keras.layers.Dense(
    len(class_names),
    activation="softmax"
)(x)

model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ==================================================
# 7. SAVE TRAINING AUTOMATICALLY
# ==================================================

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath=os.path.join(SAVE_DIR, "best_fruit_model.keras"),
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)

csv_logger = tf.keras.callbacks.CSVLogger(
    os.path.join(SAVE_DIR, "training_history.csv")
)

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True,
    verbose=1
)

# ==================================================
# 8. TRAIN MODEL
# ==================================================

print("\nStarting model training...")

history = model.fit(
    train_ds,
    validation_data=valid_ds,
    epochs=EPOCHS,
    callbacks=[checkpoint, csv_logger, early_stop]
)

# Save final model
model.save(
    os.path.join(SAVE_DIR, "fruit_ripeness_model.keras")
)

# Save training history
pd.DataFrame(history.history).to_csv(
    os.path.join(SAVE_DIR, "training_history.csv"),
    index=False
)

print("\nTraining completed successfully!")

# ==================================================
# 9. SAVE ACCURACY AND LOSS GRAPHS
# ==================================================

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig(
    os.path.join(SAVE_DIR, "training_graph.png"),
    dpi=300
)
plt.show()

# ==================================================
# 10. EVALUATE BEST MODEL
# ==================================================

best_model = tf.keras.models.load_model(
    os.path.join(SAVE_DIR, "best_fruit_model.keras")
)

test_loss, test_accuracy = best_model.evaluate(
    test_ds,
    verbose=1
)

print(f"\nTest Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# ==================================================
# 11. CLASSIFICATION REPORT
# ==================================================

y_true = np.concatenate([
    labels.numpy() for images, labels in test_ds
])

probabilities = best_model.predict(test_ds, verbose=1)
y_pred = np.argmax(probabilities, axis=1)

report = classification_report(
    y_true,
    y_pred,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0
)

print("\nClassification Report:")
print(report)

with open(
    os.path.join(SAVE_DIR, "classification_report.txt"), "w"
) as f:
    f.write(f"Test Accuracy: {test_accuracy * 100:.2f}%\n")
    f.write(f"Test Loss: {test_loss:.4f}\n\n")
    f.write(report)

# ==================================================
# 12. CONFUSION MATRIX
# ==================================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(class_names)))
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

disp.plot(cmap="Blues", values_format="d")
plt.title("Fruit Ripeness Confusion Matrix")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    os.path.join(SAVE_DIR, "confusion_matrix.png"),
    dpi=300
)
plt.show()

# ==================================================
# 13. SAVE TEST RESULTS
# ==================================================

with open(os.path.join(SAVE_DIR, "test_results.txt"), "w") as f:
    f.write(f"Test Accuracy: {test_accuracy * 100:.2f}%\n")
    f.write(f"Test Loss: {test_loss:.4f}\n")
    f.write(f"Classes: {class_names}\n")

print("\n===================================")
print("PROJECT TRAINING FINISHED!")
print("All files saved in:")
print(SAVE_DIR)
print("===================================")