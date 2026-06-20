# Handwritten Digit Recognition (CNN)

A convolutional neural network that classifies handwritten digits from the MNIST dataset, using data augmentation and dropout to improve generalization.

## Dataset

MNIST — 70,000 grayscale images (60,000 train / 10,000 test) of handwritten digits 0–9, 28×28 pixels each.

## Model Architecture

- 2× Conv2D + MaxPooling2D blocks (32 and 64 filters)
- Dropout layers (0.25, 0.5) to reduce overfitting
- Dense layer (128 units) + softmax output (10 classes)
- ~225K trainable parameters

## Data Augmentation

Applied random rotation, zoom, and translation during training only (via Keras preprocessing layers) to help the model generalize to varied handwriting styles.

## Results

| Metric | Value |
|--------|-------|
| Validation Accuracy | 98.75% |
| Test Accuracy | 98.25% |

Most common confusions: 9↔4, 9↔8, 7↔2 — visually similar digit pairs that are also genuinely ambiguous to human readers in several misclassified samples.

## Tech Stack

Python, TensorFlow/Keras, NumPy, Matplotlib, Seaborn, scikit-learn

## How to Run

\`\`\`bash
pip install -r requirements.txt
python main.py
\`\`\`

**Note:** Requires Python 3.10–3.13 (TensorFlow does not yet support 3.14). If you're on 3.14, create the virtual environment with an older Python version, e.g. `py -3.12 -m venv venv`.

## Possible Improvements

- Try a deeper architecture or more filters for higher accuracy
- Use learning rate scheduling or early stopping
- Deploy as an interactive web demo where users can draw a digit