import os
import pandas as pd
import numpy as np
import cv2
from skimage.feature import hog
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

# configurare cai si hyperparametri
train_csv       = "signal-object-detection/train.csv"   # fisier cu date de antrenare
test_csv        = "signal-object-detection/test.csv"    # fisier cu date de test
train_dir       = "signal-object-detection/train"       # director cu imaginile de antrenare
test_dir        = "signal-object-detection/test"        # director cu imaginile de test
submission_csv  = "submission_rf.csv"        # fisier unde salvam predictiile finale
img_size        = (80, 88)                              # dimensiunea la care redimensionam imaginile
test_size       = 0.20                                  # procent din train folosit pentru validare
random_state    = 42                                    # seed pentru reproductibilitate
use_grid_search = True                                 #  True pt tuning de hyperparametri

# functii ajutatoare pentru citirea csv-ului
def get_id_column(df):
    if "id" in df.columns:
        return "id"
    raise ValueError("csv-ul trebuie sa contina coloana 'id'")

def build_image_path(img_dir, file_name):
    file_name = str(file_name)
    path = os.path.join(img_dir, file_name)
    if os.path.exists(path):
        return path
    return os.path.join(img_dir, file_name + ".png")

# extragere features: HOG + statistici + contururi
def extract_features(img):
    img_resized = cv2.resize(img, img_size)              # redimensionam imaginea
    features_hog = hog(                                  # descriptor HOG pentru forma/contururi
        img_resized,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        visualize=False,
        feature_vector=True
    )

    img_mean = np.mean(img_resized)                      # intensitate medie
    img_std = np.std(img_resized)                        # deviatia standard
    img_max = np.max(img_resized)                        # intensitatea maxima
    img_p90 = np.percentile(img_resized, 90)             # percentila 90
    features_stats = np.array([img_mean, img_std, img_max, img_p90])

    blur_for_thresh = cv2.GaussianBlur(img_resized, (3, 3), 0)
    _, thresh = cv2.threshold(blur_for_thresh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    valid_contours = [c for c in contours if cv2.contourArea(c) > 5]
    num_contours = len(valid_contours)                   # numar de blob-uri
    total_area = sum(cv2.contourArea(c) for c in valid_contours) if num_contours > 0 else 0
    features_blobs = np.array([num_contours, total_area])

    final_features = np.hstack((features_hog, features_stats, features_blobs))
    return final_features

# incarcare date cu feature engineering
def load_data(csv_path, images_folder, with_labels=True):
    df = pd.read_csv(csv_path)
    id_col = get_id_column(df)
    X, y, ids = [], [], []

    for _, row in df.iterrows():
        file_name = row[id_col]
        img_path = build_image_path(images_folder, file_name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"nu s-a putut citi imaginea: {img_path}")
            continue

        features = extract_features(img)                 # transformam imaginea in vector de caracteristici
        X.append(features)
        ids.append(file_name)
        if with_labels:
            y.append(int(row["label"]))

    if with_labels:
        return np.array(X), np.array(y)
    return np.array(X), ids

# incarcare date si split train/validare
X_train, y_train = load_data(train_csv, train_dir, with_labels=True)
X_train_split, X_val, y_train_split, y_val = train_test_split(
    X_train,
    y_train,
    test_size=test_size,
    random_state=random_state,
    stratify=y_train
)

# definire model Random Forest
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_split=2,
    random_state=random_state,
    n_jobs=-1
)

# cautare hyperparametri cu GridSearchCV
if use_grid_search:
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [None, 15, 25],
        "min_samples_split": [2, 5]
    }
    grid_search = GridSearchCV(estimator=rf_model, param_grid=param_grid, cv=3, n_jobs=-1, verbose=2)
    grid_search.fit(X_train_split, y_train_split)
    print(f"cei mai buni parametri: {grid_search.best_params_}")
    rf_model = grid_search.best_estimator_
else:
    rf_model.fit(X_train_split, y_train_split)

# evaluare pe validare
y_pred = rf_model.predict(X_val)
accuracy = accuracy_score(y_val, y_pred)
print(f"accuracy validare Random Forest: {accuracy * 100:.2f}%")
print(classification_report(y_val, y_pred))
cmatrix = confusion_matrix(y_val, y_pred)

# inferenta finala vectorizata si salvare submisie
X_test, test_ids = load_data(test_csv, test_dir, with_labels=False)
test_predictions = rf_model.predict(X_test)
id_col = get_id_column(pd.read_csv(test_csv))
submission = pd.DataFrame({id_col: test_ids, "label": test_predictions})
submission.to_csv(submission_csv, index=False)
print(f"submisie salvata in: {submission_csv}")
