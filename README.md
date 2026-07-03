# Image Classification using Classical Machine Learning and Deep Learning

A Machine Learning project that compares three different approaches for **5-class image classification**:

- K-Nearest Neighbors (KNN)
- Random Forest with handcrafted features
- Convolutional Neural Network (CNN)

The project gradually increases model complexity, starting from simple pixel-based methods and ending with a modern CNN architecture using residual blocks, Squeeze-and-Excitation, Exponential Moving Average (EMA), Test Time Augmentation (TTA), and ensemble inference.

---

## Project Overview

The objective is to classify input images into one of **five classes**.

Three different models were implemented and evaluated:

| Model | Validation Accuracy |
|--------|--------------------:|
| KNN | **22.49%** |
| Random Forest | **36.89%** |
| CNN | **78.03%** |

The CNN significantly outperformed the classical machine learning approaches.

---

## Dataset Preprocessing

### Classical ML Models

- Images converted to grayscale
- Resized to **80 × 88**
- Flattened into vectors (KNN)
- Handcrafted feature extraction (Random Forest)

### CNN

- RGB images
- Resized to **256 × 110**
- ImageNet normalization
- Data augmentation during training

---

## Models

### 1. K-Nearest Neighbors

The baseline model uses raw grayscale pixel values.

**Pipeline**

- Grayscale conversion
- Resize to 80×88
- Flatten image
- Euclidean distance
- Majority vote (K = 5)

**Advantages**

- Very simple
- No training required

**Limitations**

- Sensitive to noise
- Sensitive to image translation
- Slow inference on large datasets

---

### 2. Random Forest

Instead of raw pixels, handcrafted features are extracted.

Features include:

- Histogram of Oriented Gradients (HOG)
- Mean intensity
- Standard deviation
- Maximum intensity
- 90th percentile intensity
- Number of contours
- Total contour area

Configuration:

- 200 trees
- Bootstrap sampling
- Majority voting
- Optional GridSearchCV for hyperparameter tuning

---

### 3. Convolutional Neural Network

The final model is a custom CNN built with **PyTorch**.

Main components:

- Residual blocks
- Batch Normalization
- SiLU activation
- Squeeze-and-Excitation (SE)
- Adaptive Average + Max Pooling
- Fully connected classifier

Architecture:

```
Input
   ↓
Conv Stem
   ↓
Residual SE Block ×5
   ↓
Adaptive Pooling
   ↓
Linear Layers
   ↓
5-Class Output
```

---

## Training Strategy

The CNN uses several modern training techniques:

- 5-Fold Stratified Cross Validation
- AdamW optimizer
- OneCycleLR scheduler
- Label Smoothing
- Early Stopping
- Exponential Moving Average (EMA)
- Automatic Mixed Precision (AMP)
- Test Time Augmentation (TTA)

---

## Hyperparameters

| Parameter | Value |
|-----------|-------|
| Image Size | 256 × 110 |
| Epochs | 55 |
| Batch Size | 64 |
| Optimizer | AdamW |
| Max Learning Rate | 6e-4 |
| Weight Decay | 1.5e-4 |
| Label Smoothing | 0.03 |
| EMA Decay | 0.995 |
| Cross Validation | 5 folds |
| Early Stopping | Patience = 10 |

---

## Results

| Model | Main Features | Validation Accuracy |
|--------|--------------|--------------------:|
| KNN | Raw grayscale pixels | **22.49%** |
| Random Forest | HOG + Statistics + Contours | **36.89%** |
| CNN | Residual CNN + EMA + TTA | **78.03%** |

---

## Technologies Used

- Python
- PyTorch
- NumPy
- OpenCV
- scikit-learn
- torchvision
- matplotlib

---

## Future Improvements

- Transfer learning (EfficientNet, ConvNeXt, ResNet)
- Hyperparameter optimization with Optuna
- Better augmentation policies
- Class balancing techniques
- Model quantization for faster inference

---

## Conclusion

This project demonstrates the evolution from traditional machine learning methods to deep learning for image classification.

While KNN and Random Forest provide useful baselines, the custom CNN learns hierarchical visual representations directly from the data and achieves a **validation accuracy of 78.03%**, making it the best-performing approach among the tested models.

---

