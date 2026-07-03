import os
import pandas as pd
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

# configurare paths si hyperparametri
train_csv       = "signal-object-detection/train.csv"   # fisier cu date de antrenare
test_csv        = "signal-object-detection/test.csv"    # fisier cu date de test
train_dir       = "signal-object-detection/train"       # director cu imaginile de antrenare
test_dir        = "signal-object-detection/test"        # director cu imaginile de test
submission_csv  = "knn_submission.csv"                  # fisier unde salvam predictiile finale
img_size        = (80, 88)                              # dimensiunea la care redimensionam imaginile
n_neighbors     = 5                                     # numarul de vecini pentru KNN
test_size       = 0.20                                  # procent din train folosit pentru validare
random_state    = 42                                    # seed pentru reproductibilitate

# functii pentru citirea csv-ului
def get_id_column(df):
    if "id" in df.columns:
        return "id"                                     # coloana folosita in competitia mea
    raise ValueError("csv-ul trebuie sa contina coloana 'id' sau 'image_id'")

def build_image_path(img_dir, file_name):
    file_name = str(file_name)
    path = os.path.join(img_dir, file_name)
    if os.path.exists(path):
        return path
    return os.path.join(img_dir, file_name + ".png")    # fallback daca nu apare extensia

# incarcare imagini grayscale + flatten
def load_data(csv_path, images_folder, with_labels=True):
    df = pd.read_csv(csv_path)
    id_col = get_id_column(df)                          # determinam coloana cu numele imaginii

    X = []                                              # lista pentru vectorii de pixeli
    y = []                                              # lista pentru etichete
    ids = []                                            # lista pentru id-uri la test

    for _, row in df.iterrows():
        file_name = row[id_col]                         # preluam numele imaginii
        img_path = build_image_path(images_folder, file_name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)# incarcam imaginea grayscale

        if img is None:
            print(f"nu s-a putut citi imaginea: {img_path}")
            continue

        img_resized = cv2.resize(img, img_size)         # redimensionam imaginea
        img_flattened = img_resized.flatten()           # transformam imaginea in vector
        X.append(img_flattened)                         # adaugam vectorul in dataset
        ids.append(file_name)                           # pastram id-ul pentru submissie

        if with_labels:
            y.append(int(row["label"]))                 # salvam eticheta reala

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

# definire si antrenare model KNN
knn_model = KNeighborsClassifier(
    n_neighbors=n_neighbors,
    metric="euclidean"
)
knn_model.fit(X_train_split, y_train_split)             # antrenam modelul

# evaluare pe validare

y_pred = knn_model.predict(X_val)                       # predictii pe setul de validare
accuracy = accuracy_score(y_val, y_pred)                # calcul acuratete
print(f"accuracy validare KNN: {accuracy * 100:.2f}%")
print(classification_report(y_val, y_pred))             # raport pe clase

cmatrix = confusion_matrix(y_val, y_pred)               # matrice de confuzie

# plot matrice de confuzie cu valori
plt.figure(figsize=(6, 5))
plt.imshow(cmatrix, interpolation="nearest", cmap="Blues")
plt.title("matrice de confuzie validare - KNN")
plt.xlabel("predicted")
plt.ylabel("true")
plt.colorbar()
ticks = np.arange(cmatrix.shape[0])
plt.xticks(ticks, ticks)
plt.yticks(ticks, ticks)
th = cmatrix.max() / 2.0
for i in range(cmatrix.shape[0]):
    for j in range(cmatrix.shape[1]):
        plt.text(j, i, cmatrix[i, j], ha="center", va="center", color="white" if cmatrix[i, j] > th else "black")
plt.tight_layout()
plt.savefig("knn_matrice_confuzie.png")
plt.show()

# inferenta finala vectorizata si salvare submissie
X_test, test_ids = load_data(test_csv, test_dir, with_labels=False)
test_predictions = knn_model.predict(X_test)            # predictie pe toate imaginile o singura data
id_col = get_id_column(pd.read_csv(test_csv))
submission = pd.DataFrame({id_col: test_ids, "label": test_predictions})
submission.to_csv(submission_csv, index=False)
print(f"submissie salvata in: {submission_csv}")
