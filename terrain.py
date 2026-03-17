# -------------------------------------------------------------
#   TERRAIN CLASSIFICATION USING CNN (GRASSLAND / HILLY / ROAD)
# -------------------------------------------------------------
# This program does 3 things:
# 1. Loads dataset from directory
# 2. Trains a CNN model using Keras
# 3. Takes an image path from user & predicts the terrain type
#
# The code is kept simple and long with lots of comments
# so it's readable for college-level submission.
# -------------------------------------------------------------

import tensorflow as tf
import numpy as np
import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
import matplotlib.pyplot as plt

# -------------------------------------------------------------
#               SETTINGS AND PARAMETERS
# -------------------------------------------------------------

# Path to dataset (EDIT THIS)
# Inside this folder, folders must be:
#    grassland/
#    hilly/
#    road/
DATASET_PATH = "/home/mishra1/datasets/terrain"

IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 10

MODEL_NAME = "terrain_classifier_keras.h5"

# -------------------------------------------------------------
#               CHECK DATASET
# -------------------------------------------------------------

if not os.path.exists(DATASET_PATH):
    print("Error: Dataset path does not exist:", DATASET_PATH)
    exit()

print("Dataset found at:", DATASET_PATH)
print("Classes found:", os.listdir(DATASET_PATH))
print("----------------------------------------------------")

# -------------------------------------------------------------
#       DATA AUGMENTATION AND DATA LOADING
# -------------------------------------------------------------

print("Preparing ImageDataGenerator...")

data_gen = ImageDataGenerator(
    rescale=1./255,       # normalize pixel values
    validation_split=0.2, # 20% data for validation
    rotation_range=20,    # random rotation
    zoom_range=0.2,       # random zoom
    horizontal_flip=True  # random flip
)

train_data = data_gen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training"
)

val_data = data_gen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation"
)

print("Training samples:", train_data.samples)
print("Validation samples:", val_data.samples)
print("----------------------------------------------------")

# -------------------------------------------------------------
#               BUILDING THE CNN MODEL
# -------------------------------------------------------------

print("Building CNN model...")

model = Sequential()

# 1st conv block
model.add(Conv2D(32, (3,3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)))
model.add(MaxPooling2D((2,2)))

# 2nd conv block
model.add(Conv2D(64, (3,3), activation='relu'))
model.add(MaxPooling2D((2,2)))

# 3rd conv block
model.add(Conv2D(128, (3,3), activation='relu'))
model.add(MaxPooling2D((2,2)))

# Flatten + Dense layers
model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.3))  # avoid overfitting
model.add(Dense(3, activation='softmax'))  # 3 classes

model.summary()

# -------------------------------------------------------------
#               COMPILE THE MODEL
# -------------------------------------------------------------

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("Model compiled successfully!")
print("----------------------------------------------------")

# -------------------------------------------------------------
#               TRAIN THE MODEL
# -------------------------------------------------------------

print("Starting training...")

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS
)

print("Training complete!")
print("----------------------------------------------------")

# -------------------------------------------------------------
#               SAVE THE MODEL
# -------------------------------------------------------------

model.save(MODEL_NAME)
print(f"Model saved as {MODEL_NAME}")
print("----------------------------------------------------")

# -------------------------------------------------------------
#               (OPTIONAL) PLOT TRAINING GRAPH
# -------------------------------------------------------------

plt.figure(figsize=(8,5))
plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("Model Accuracy")
plt.ylabel("Accuracy")
plt.xlabel("Epoch")
plt.legend()
plt.show()

# -------------------------------------------------------------
#               PREDICTION SECTION
# -------------------------------------------------------------

print("\nNow the model can classify a single image.")
print("Enter the full path of the test image:")
test_img_path = input("Image Path: ").strip()

if not os.path.isfile(test_img_path):
    print("Error: File not found:", test_img_path)
    exit()

print("\nLoading model for prediction...")
model = tf.keras.models.load_model(MODEL_NAME)

# Class names
CLASS_NAMES = ["grassland", "hilly", "road"]

# Prediction function
def predict_image(image_path):
    img = load_img(image_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    result = model.predict(img_array)
    class_index = np.argmax(result)
    confidence = result[0][class_index]

    print("\n-------------------- RESULT --------------------")
    print("Predicted Class :", CLASS_NAMES[class_index])
    print("Confidence      :", f"{confidence*100:.2f} %")
    print("------------------------------------------------")

    # Show the image
    plt.imshow(load_img(image_path))
    plt.title(f"Prediction: {CLASS_NAMES[class_index]}")
    plt.axis('off')
    plt.show()

# Run prediction
predict_image(test_img_path)
