import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# ==========================================
# STEP 1: SET PROJECT PATHS
# ==========================================

BASE_DIR = r"C:\CV_Project"
SAVE_DIR = os.path.join(BASE_DIR, "saved_model")

MODEL_PATH = os.path.join(SAVE_DIR, "best_fruit_model.keras")
CLASS_PATH = os.path.join(SAVE_DIR, "class_names.json")

# Find the test folder
test_dir = None

for root, dirs, files in os.walk(BASE_DIR):
    dirs[:] = [
        d for d in dirs
        if d not in ["saved_model", "venv", ".venv", "__pycache__"]
    ]

    if os.path.basename(root).lower() == "test":
        if any(os.path.isdir(os.path.join(root, d)) for d in os.listdir(root)):
            test_dir = root
            break

if test_dir is None:
    raise FileNotFoundError(
        "Test folder not found. Check your dataset location."
    )

print("\nSTEP 1: Dataset found:", test_dir)

# ==========================================
# STEP 2: LOAD MODEL AND CLASS NAMES
# ==========================================

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_PATH, "r") as file:
    class_names = json.load(file)

print("\nSTEP 2: Model loaded successfully")
print("Classes:", class_names)

# ==========================================
# STEP 3: LOAD TEST IMAGES
# ==========================================

test_ds = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    image_size=(224, 224),
    batch_size=32,
    shuffle=False
)

dataset_classes = test_ds.class_names

# Collect actual labels
actual_dataset = np.concatenate([
    labels.numpy() for images, labels in test_ds
])

print("\nSTEP 3: Test images loaded:", len(actual_dataset))

# ==========================================
# STEP 4: PREDICT TEST IMAGES
# ==========================================

probabilities = model.predict(test_ds, verbose=1)
predicted_model = np.argmax(probabilities, axis=1)

# Convert dataset labels to the model's class order
actual = np.array([
    class_names.index(dataset_classes[i])
    for i in actual_dataset
])

# Predictions are already in the model's class order
predicted = predicted_model

print("\nSTEP 4: Predictions completed")

# ==========================================
# STEP 5: CALCULATE METRICS
# ==========================================

accuracy = accuracy_score(actual, predicted)

precision = precision_score(
    actual, predicted, average="weighted", zero_division=0
)

recall = recall_score(
    actual, predicted, average="weighted", zero_division=0
)

f1 = f1_score(
    actual, predicted, average="weighted", zero_division=0
)

print("\nSTEP 5: Evaluation Results")
print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1-Score  : {f1 * 100:.2f}%")

# ==========================================
# STEP 6: CONFUSION MATRIX WITH METRICS
# ==========================================

cm = confusion_matrix(
    actual,
    predicted,
    labels=list(range(len(class_names)))
)

fig, (ax1, ax2) = plt.subplots(
    1, 2,
    figsize=(15, 7),
    gridspec_kw={"width_ratios": [1.4, 1]}
)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names,
    ax=ax1
)

ax1.set_title("Fruit Ripeness Confusion Matrix")
ax1.set_xlabel("Predicted Class")
ax1.set_ylabel("Actual Class")

ax2.axis("off")

metrics_text = (
    "MODEL EVALUATION\n\n"
    f"Accuracy  : {accuracy * 100:.2f}%\n\n"
    f"Precision : {precision * 100:.2f}%\n\n"
    f"Recall    : {recall * 100:.2f}%\n\n"
    f"F1-Score  : {f1 * 100:.2f}%\n\n"
    f"Test Images: {len(actual)}\n"
    f"Classes: {len(class_names)}"
)

ax2.text(
    0.05, 0.85,
    metrics_text,
    fontsize=14,
    verticalalignment="top",
    family="monospace",
    bbox=dict(
        boxstyle="round,pad=0.8",
        facecolor="lightblue"
    )
)

plt.tight_layout()

output_path = os.path.join(
    SAVE_DIR, "confusion_matrix_with_metrics.png"
)

plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close()

# ==========================================
# STEP 7: SAVE CLASSIFICATION REPORT
# ==========================================

report = classification_report(
    actual,
    predicted,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0
)

report_path = os.path.join(
    SAVE_DIR, "classification_report.txt"
)

with open(report_path, "w") as file:
    file.write(f"Accuracy: {accuracy * 100:.2f}%\n\n")
    file.write(report)

print("\nSTEP 7: Classification Report")
print(report)

print("\nALL RESULTS SAVED SUCCESSFULLY!")
print("Confusion Matrix:", output_path)
print("Classification Report:", report_path)