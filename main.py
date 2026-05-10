# ============================================================
#                     PART 1 - DATA ENGINEER
#              Data Preparation & Preprocessing
# ============================================================

# --- STEP 1: Import Libraries ---
import numpy as np
import cv2
import os
import matplotlib.pyplot as plt
import subprocess
import sys

from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input


print("=" * 55)
print("         PART 1 - DATA PREPARATION")
print("=" * 55)

# --- STEP 2: Parameters ---
IMG_SIZE    = 32
NUM_CLASSES = 43
DATASET_PATH = "Train"
TEST_SIZE    = 0.2
RANDOM_SEED  = 42

# --- STEP 3: Load Images ---
data   = []
labels = []

print("Loading dataset images...")

for label in sorted(os.listdir(DATASET_PATH)):
    class_path = os.path.join(DATASET_PATH, label)
    if not os.path.isdir(class_path):
        continue
    for img_name in os.listdir(class_path):
        try:
            img_path = os.path.join(class_path, img_name)
            image = cv2.imread(img_path)
            if image is None:
                continue
            image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # BGR → Grayscale
            
            # Equalize the lighting
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4,4))
            image = clahe.apply(image)
            
            data.append(image)
            labels.append(int(label))
        except:
            continue

print(f"Loaded: {len(data)} images across {NUM_CLASSES} classes.")

# --- STEP 4: Convert to Arrays ---
data   = np.array(data,   dtype="float32")
labels = np.array(labels, dtype="int32")

# --- STEP 5: Normalize [0,255] → [0.0, 1.0] ---
data = data / 255.0

# Expand dimensions to make it (samples, 32, 32, 1)
data_images = np.expand_dims(data, axis=-1)

# --- STEP 6: Flatten for MLP (samples, 32×32×3) = (samples, 3072) ---
data_flat = data.reshape(data.shape[0], -1)

# --- STEP 7: One-Hot Encoding ---
labels_encoded = to_categorical(labels, num_classes=NUM_CLASSES)

# --- STEP 8: Stratified Train/Test Split ---
# stratify=labels → every class is represented equally in both sets
X_train, X_test, y_train, y_test = train_test_split(
    data_flat,
    labels_encoded,
    test_size=TEST_SIZE,
    random_state=RANDOM_SEED,
    stratify=labels
)

# Image copies (same split) for the augmentation generator
X_train_img, X_test_img, _, _ = train_test_split(
    data_images,
    labels_encoded,
    test_size=TEST_SIZE,
    random_state=RANDOM_SEED,
    stratify=labels
)

# --- STEP 9: Data Augmentation Generator ---
datagen = ImageDataGenerator(
    rotation_range=5,  # Slight rotation is okay
    zoom_range=0.05,   # Slight zoom is okay
    # REMOVED shifting so the MLP learns strict pixel coordinates
)
datagen.fit(X_train_img)

print("\n" + "=" * 55)
print("   DATA PREPARATION COMPLETED SUCCESSFULLY")
print("=" * 55)
print(f"  Image Size        : {IMG_SIZE} x {IMG_SIZE} px")
print(f"  Number of Classes : {NUM_CLASSES}")
print(f"  Features/Image    : {IMG_SIZE * IMG_SIZE * 3}  (flattened)")
print(f"  Total Samples     : {len(X_train) + len(X_test)}")
print(f"  Training Samples  : {len(X_train)}")
print(f"  Testing Samples   : {len(X_test)}")
print("=" * 55)
print("  → X_train, X_test, y_train, y_test  : ready")
print("  → X_train_img                        : ready")
print("  → datagen                            : ready")
print("=" * 55)


# ============================================================
#                     PART 2 - ML ARCHITECT
#                    Core Model Building
# ============================================================
print("\n" + "=" * 55)
print("         PART 2 - CORE MODEL BUILDING (MLP)")
print("=" * 55)

def build_mlp_model(input_dim, num_classes):
    """
    Constructs a Multi-Layer Perceptron (MLP) architecture using TensorFlow.
    """
    model = Sequential(name="Image_Classification_MLP")

    # --- Input Layer ---
    # Receives the flattened 1D array (3072 features) from Part 1
    model.add(Input(shape=(input_dim,), name="Input_Layer"))

    # --- Hidden Layers ---
    # Using Sigmoid activation for hidden representations
    model.add(Dense(512, activation='sigmoid', name="Hidden_Layer_1"))
    model.add(Dense(256, activation='sigmoid', name="Hidden_Layer_2"))
    model.add(Dense(128, activation='sigmoid', name="Hidden_Layer_3"))

    # --- Output Layer ---
    # SoftMax converts output logits to probabilities
    model.add(Dense(num_classes, activation='softmax', name="Output_Layer"))

    # --- Compilation ---
    # Utilizing the Adam optimizer and categorical crossentropy for multi-class classification
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model

# Calculate input dimension dynamically from the flattened training data
INPUT_DIM = X_train.shape[1]

print("Building the MLP architecture...")
mlp_model = build_mlp_model(input_dim=INPUT_DIM, num_classes=NUM_CLASSES)

# Display the model architecture table
mlp_model.summary()

print("\n" + "=" * 55)
print("   MODEL ARCHITECTURE COMPLETED SUCCESSFULLY")
print("=" * 55)


# ============================================================
#            PART 3 - OPTIMIZATION & TESTING ENGINEER
#                     Model Evaluation
# ============================================================
from tensorflow.keras.optimizers import Adam

print("\n" + "=" * 55)
print("         PART 3 - MODEL EVALUATION & TRAINING")
print("=" * 55)

# --- STEP 1: Hyperparameter Tuning Setup ---
# learning rates and Mini-Batch sizes as required by your role.
LEARNING_RATE = 0.001
BATCH_SIZE    = 64    # Mini-Batch Training Mode
EPOCHS        = 20

print(f"Configuring training parameters:")
print(f" -> Learning Rate : {LEARNING_RATE}")
print(f" -> Batch Size    : {BATCH_SIZE} (Mini-Batch Mode)")
print(f" -> Epochs        : {EPOCHS}")

# Re-compiling the model to apply the explicit learning rate for tuning
mlp_model.compile(
    optimizer=Adam(learning_rate=LEARNING_RATE),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# --- STEP 2: Execute Training Process ---
print("\nStarting the training process...")
history = mlp_model.fit(
    X_train, 
    y_train,
    validation_data=(X_test, y_test),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    verbose=1
)

# --- STEP 3: Plot Loss/Accuracy Curves ---
# Plotting helps ensure the gradient isn't vanishing and 
# the model isn't getting stuck in local minima.
print("\nGenerating performance plots...")

plt.figure(figsize=(14, 5))

# Subplot 1: Model Accuracy
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy', color='blue', linewidth=2)
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', color='orange', linewidth=2)
plt.title('Model Accuracy per Epoch')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend(loc='lower right')
plt.grid(True, linestyle='--', alpha=0.7)

# Subplot 2: Model Loss
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss', color='red', linewidth=2)
plt.plot(history.history['val_loss'], label='Validation Loss', color='orange', linewidth=2)
plt.title('Model Loss per Epoch')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend(loc='upper right')
plt.grid(True, linestyle='--', alpha=0.7)

plt.tight_layout()
plt.show()

# --- STEP 4: Final Evaluation ---
test_loss, test_acc = mlp_model.evaluate(X_test, y_test, verbose=0)

print("\n" + "=" * 55)
print("   TRAINING & EVALUATION COMPLETED SUCCESSFULLY")
print("=" * 55)
print(f"  Final Test Accuracy : {test_acc * 100:.2f}%")
print(f"  Final Test Loss     : {test_loss:.4f}")
print("=" * 55)


mlp_model.save("mlp_model.h5")
subprocess.Popen([sys.executable, "gui.py"])