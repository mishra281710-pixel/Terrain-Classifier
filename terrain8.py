import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
from joblib import dump, Parallel, delayed

# ==========================
# SETTINGS
# ==========================

DATASET_DIR = "/home/mishra1/datasets/terrain"       # folder with subfolders: grassland, hilly, road
CLASSES = ["grassland", "hilly", "road"]
IMG_SIZE = 64                 # smaller size for faster HOG
MODEL_PATH = "terrain_linear_svm_model.pkl"
SCALER_PATH = "terrain_scaler.pkl"
NUM_CORES = -1                # use all CPU cores for parallel processing

# ==========================
# HOG FEATURE EXTRACTOR
# ==========================

def extract_hog_features(image_path):
    """
    Reads an image, converts to grayscale, resizes, and computes HOG features.
    HOG descriptor is created inside the function to avoid pickling issues.
    """
    hog = cv2.HOGDescriptor(
        _winSize=(IMG_SIZE, IMG_SIZE),
        _blockSize=(16, 16),
        _blockStride=(8, 8),
        _cellSize=(8, 8),
        _nbins=9
    )

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    features = hog.compute(img)
    return features.flatten()

# ==========================
# LOAD DATASET
# ==========================

features = []
labels = []

print("Loading dataset and extracting HOG features...")

for idx, cls in enumerate(CLASSES):
    folder_path = os.path.join(DATASET_DIR, cls)
    if not os.path.exists(folder_path):
        print(f"WARNING: Folder not found → {folder_path}")
        continue
    
    img_paths = [os.path.join(folder_path, f) for f in os.listdir(folder_path)]

    # Parallel HOG extraction
    feats = Parallel(n_jobs=NUM_CORES)(
        delayed(extract_hog_features)(p) for p in img_paths
    )
    
    for f in feats:
        if f is not None:
            features.append(f)
            labels.append(idx)

features = np.array(features)
labels = np.array(labels)

print("Dataset loaded!")
print("Total samples:", len(labels))

# ==========================
# NORMALIZE FEATURES
# ==========================

scaler = StandardScaler()
features = scaler.fit_transform(features)

# ==========================
# TRAIN–TEST SPLIT
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    features, labels, test_size=0.2, random_state=42, stratify=labels
)

# ==========================
# TRAIN LINEAR SVM
# ==========================

print("\nTraining Linear SVM classifier...")
clf = LinearSVC(max_iter=5000, dual=False)  # dual=False is faster for n_samples > n_features
clf.fit(X_train, y_train)
print("Training completed!")

# ==========================
# EVALUATE
# ==========================

print("\nEvaluating model...")
y_pred = clf.predict(X_test)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=CLASSES))

print("Accuracy:", accuracy_score(y_test, y_pred))

# ==========================
# SAVE MODEL & SCALER
# ==========================

dump(clf, MODEL_PATH)
dump(scaler, SCALER_PATH)
print(f"\nModel saved as {MODEL_PATH}")
print(f"Scaler saved as {SCALER_PATH}")
