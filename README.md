# 🌐 AI-Based Network Congestion Detection

A **PyQt5 desktop application** that detects network congestion using two
machine-learning models — **Logistic Regression** and **Random Forest** —
both implemented entirely from scratch in pure Python (no scikit-learn,
TensorFlow, or PyTorch).

## What This Project Does

The application generates 1,000 synthetic network traffic samples, trains two
classifiers on them, and provides an interactive dark-themed UI for exploring
model performance, making real-time predictions, running live simulations, and
exporting results.

**Key question it answers:** _Given current throughput, packet loss, delay, and
jitter, is the network congested?_

## Features

| Area | Details |
|------|---------|
| **Data** | 1,000 mock samples with 4 features (throughput, packet loss, delay, jitter) and a binary congestion label |
| **Models** | Logistic Regression (gradient descent, BCE loss) and Random Forest (Gini-impurity trees, bootstrap aggregation) — **zero ML library dependencies** |
| **UI** | Dark-themed (Catppuccin Mocha) PyQt5 interface with 7 interactive chart tabs |
| **Charts** | PyQTGraph: distributions, scatter, loss curve, confusion matrices, ROC, feature importance. Matplotlib: live simulation |
| **Threading** | Training runs in a `QThread` with a live progress bar |
| **Simulation** | Real-time mode streams readings at 1 Hz with auto-classification and scrolling charts |
| **Confusion Matrix** | Per-model heatmaps with counts, percentages, and cell type labels (TN/FP/FN/TP) |
| **Export** | One-click JSON export of all predictions, metrics, and confusion matrix data |

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the application
python main.py
```

### Requirements

- **Python 3.8+**
- **PyQt5** >= 5.15
- **pyqtgraph** >= 0.13
- **NumPy** >= 1.24
- A graphical display environment (X11, Wayland, macOS, or Windows)

## How to Use

1. **Train** — Click **"📊 Generate Data & Train Models"**. The progress bar
   shows LR training (0–50%), RF training (50–90%), and evaluation (90–100%).

2. **Explore** — Browse 7 chart tabs: feature distributions, scatter plot,
   training loss, per-model confusion matrices, ROC curves, feature importance,
   and live simulation.

3. **Predict** — Enter network values on the left panel and click
   **"🔮 Predict Congestion"** for instant results from both models with
   confidence percentages.

4. **Simulate** — Click **"▶ Start Simulation"** for real-time monitoring.
   Mock readings stream in every second, classified and charted live.

5. **Export** — Click **"💾 Export JSON"** to save predictions, probabilities,
   metrics, and confusion matrix data to a JSON file.

6. **Re-train** — Click train again anytime. Everything resets automatically.

## Project Structure

```
main.py               # Entry point — launches QApplication
main_window.py        # Dark-themed PyQt5 UI, chart tabs, simulation
training_worker.py    # QThread worker for background training
ml_models.py          # LR, Decision Tree, Random Forest, metrics (pure Python)
data_generator.py     # Mock data generation, train/test split, normalisation
requirements.txt      # Python dependencies
DOCUMENTATION.md      # Full technical documentation (markdown)
DOCUMENTATION.pdf     # Full technical documentation (PDF)
generate_pdf.py       # Script to regenerate the PDF
README.md             # This file
```

## Model Performance

On the default dataset (1,000 samples, seed 42, 80/20 split):

| Metric | Logistic Regression | Random Forest |
|--------|--------------------:|---------------|
| Accuracy | **97.5%** | 96.0% |
| Precision | 94.6% | **96.5%** |
| Recall | **100.0%** | 94.3% |
| F1 Score | **97.2%** | 95.4% |
| AUC | **0.9999** | 0.9967 |

## Documentation

For full technical details including system architecture, algorithm
implementations, data generation logic, UI component descriptions, and
example prediction scenarios, see:

- **[DOCUMENTATION.md](DOCUMENTATION.md)** — detailed markdown documentation
- **[DOCUMENTATION.pdf](DOCUMENTATION.pdf)** — same content as a formatted PDF

### Regenerating the PDF

```bash
# Install PDF toolchain (one time)
pip install markdown weasyprint

# Generate DOCUMENTATION.pdf
python generate_pdf.py
```

## License

This project is provided for educational and demonstration purposes.
