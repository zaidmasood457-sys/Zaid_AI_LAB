# Laboratory 6 Report — Handwritten Digit Recognition (CNN)

**Course:** Introduction to Artificial Intelligence (AI–101L)  
**Files:** `Digits Recognition.ipynb`, `train.csv`, `test.csv`, `images.png`, `report.md`

---

## Dataset & Preprocessing
- **Training set (`train.csv`):** `(42000, 785)` (label + 784 pixel columns), normalized to `[0, 1]` and reshaped to `(42000, 28, 28, 1)`.
- **Train / Validation Split:** `33,600` training samples and `8,400` stratified validation samples (`test_size=0.2, random_state=42`).

---

## CNN Model & Training Results (TensorFlow 2.22.0)
- **Architecture:** `Conv2D(32, 3x3) -> ReLU -> MaxPooling2D(2x2) -> Conv2D(64, 3x3) -> ReLU -> MaxPooling2D(2x2) -> Flatten -> Dense`
- **Optimizer / Loss:** `adam`, `sparse_categorical_crossentropy`, 10 epochs, batch size 64.
- **Epoch 1:** `accuracy: 0.9109`, `loss: 0.2928`, `val_accuracy: 0.9720`, `val_loss: 0.0951`
- **Epoch 10:** `accuracy: 0.9945`, `loss: 0.0167`, `val_accuracy: 0.9876`, `val_loss: 0.0505` (best `val_accuracy: 0.9880` at Epoch 9)
- **Test sample (`test.csv`, `idx=5`):** `Predicted label: 7`
