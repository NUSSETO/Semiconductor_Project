# 🔬 Wafer Map Defect Classification using CNN

![Python](https://img.shields.io/badge/python-3.11+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10+-orange.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Accuracy](https://img.shields.io/badge/accuracy-89%25-brightgreen.svg)

An automated defect classification system for semiconductor wafer maps using Convolutional Neural Networks (CNN) to identify and categorize spatial defect patterns.

## 🖐️ Try it

Double-click `playground.html`. Nothing to install and no server: the trained network runs in the browser.

- **Draw**: paint defects on a wafer and watch the answer change.
- **You vs the model**: name the pattern on ten wafers and compare your score with the network's. Pick real wafers, or made-up ones that get fainter every round.

The page uses the second model (see [Results](#results)). Its 216 real wafers (`web/real_wafers.js`) are drawn at random from the final test described there, 24 per class and at most 70 dies across, so odd and mislabelled ones are among them. The examples and the made-up wafers come from `web/patterns.js`; scores on those say nothing about the accuracy reported below.

After training a new model, run `python tools/export_weights.py` to update the page.

## 📋 Table of Contents
- [Overview](#overview)
- [Business Value](#business-value)
- [Dataset](#dataset)
- [Installation](#installation)
- [Project Workflow](#project-workflow)
- [Results](#results)
- [Model Architecture](#model-architecture)
- [Usage](#usage)

---

## 🎯 Overview

This project develops an **Automated Defect Classification** system using **Convolutional Neural Networks (CNN)** to automatically categorize spatial defect patterns on semiconductor wafer maps. The system aims to:

- Replace manual inspection processes
- Reduce human error in defect classification
- Accelerate identification of process anomalies
- Enable faster Root Cause Analysis (RCA)

## 💼 Business Value

In semiconductor manufacturing, wafer map patterns provide critical insights into fabrication process health. This automated system delivers:

### **Yield Ramp-Up** 🚀
Rapid identification of defect clusters (e.g., Scratch, Edge-Ring) enables process engineers to perform Root Cause Analysis faster.

### **Cost Reduction** 💰
Automating classification reduces the "man-to-machine" ratio and minimizes misclassification risks due to operator fatigue.

### **Process Monitoring** 🔍
Detecting systematic patterns vs. random defects helps pinpoint specific faulty process steps, such as:
- Etching uniformity issues
- CMP (Chemical Mechanical Planarization) handling errors
- Equipment-specific failures

---

## 📊 Dataset

**Source**: [WM811K Wafer Map Dataset](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map)

### Dataset Characteristics:
- **Scale**: 811,000+ wafer maps
- **Format**: 2D images with pixel values representing die status
  - `0`: Background
  - `1`: Good Die
  - `2`: Defective Die
- **Classes**: 9 categories
  - 8 defect patterns: Center, Donut, Edge-Loc, Edge-Ring, Loc, Random, Scratch, Near-full
  - 1 normal class: None
- **Challenge**: Natural class imbalance (common in manufacturing data)

> Please be aware that the original dataset (WM-811K) contains a typo in the column header: `trianTestLabel` is used instead of `trainTestLabel`.
> To maintain compatibility with the raw data, this project uses the original spelling (`trianTestLabel`) throughout the codebase.

### Defect Pattern Distribution

![Defect Distribution](img/Defect_distribution.png)

The dataset exhibits significant class imbalance, with Edge-Ring and Edge-Loc being the most common defect types.

### Defect Size Distribution

![Defect Size Distribution](img/Defect_size.png)

---

## 🛠️ Installation

### Prerequisites
- Python 3.11+
- pip package manager

### Setup

1. **Clone the repository**
```bash
git clone https://github.com/NUSSETO/Semiconductor_Project.git
cd Semiconductor_Project
```

2. **Create virtual environment** (recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Download dataset**
- Download the WM811K dataset from [Kaggle](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map)
- Place `LSWMD.pkl` in the `data/` directory (`data/LSWMD.pkl`)

---

## 🔄 Project Workflow

### 1. **Exploratory Data Analysis (EDA)**
- Analyze class distribution
- Visualize spatial defect patterns
- Understand data characteristics

### 2. **Data Preprocessing**
![Resize Example](img/Resize_example.png)

- Resize wafer maps to standardized dimensions (64×64 and 96x96 for comparative analysis)
- One-hot encode the three die states (background, good, defective)
- Handle class imbalance with class weights

### 3. **Model Architecture**
Design and train CNN tailored for spatial pattern recognition:
- Convolutional layers for feature extraction
- MaxPooling for dimensionality reduction
- Dense layers for classification
- Dropout for regularization

### 4. **Training & Optimization**

- Monitor training/validation metrics
- Optimize hyperparameters
- Implement data augmentation

### 5. **Error Analysis**
Investigate model performance through confusion matrices:

**Initial Model Performance:**
![Original Confusion Matrix](img/Original_CM.png)

**After First Optimization:**
![Second Confusion Matrix](img/Second_CM.png)

**Final Model Performance:**
![Final Confusion Matrix](img/Final_CM.png)

---

## 📈 Results

### Model Performance Metrics

All numbers come from the same 47,612 wafers: every wafer of 40% of the production lots in the dataset's `Test` part, 3,120 with a defect and 44,492 normal ones. No model was trained on them or chosen by them.

| Which of the 8 patterns is it? | First model (`main.ipynb`) | Second model, first version (`f7f24d3`) | Second model (`tools/train.py`) |
|--------|-------|-------|-------|
| **Accuracy** | 77% | 82% | 89% |
| **Macro F1** | 0.76 | 0.82 | 0.88 |
| **Weakest class** | Scratch, F1 0.61 | Donut, F1 0.73 | Donut, F1 0.82 |
| **Model size** | ~19 MB | 1.7 MB | 2.3 MB |

The first model only knows the 8 patterns. The second also knows normal wafers (`none`), which makes its task harder:

| With "normal" as a ninth answer | First version | Second model |
|--------|-------|-------|
| **Normal wafers recognised** | 98.3% | 98.2% |
| **Defective wafers noticed** | 78% | 91%; the other 9% are taken for normal |
| **Macro F1 over 9 classes** | 0.73 | 0.80 |

Normal wafers are 14 times as common in this test, so even 2% false alarms are many: of the wafers it calls defective, about a fifth are normal ones.

What the second model does differently from the first: lots are never shared between training and testing (wafers of one lot look alike), every wafer is turned, mirrored, and given noise while training, and the network ends in an average over the map instead of a large dense layer.

What changed since its first version (how much each change contributed was not measured separately):
- **More varied wafers.** The `Training` and `Test` parts of the dataset are very different mixes. The first version learned from the `Training` part alone; now the lots of the `Test` part that are not needed for choosing (15%) or for these numbers (40%) are trained on, too.
- **Shrinking by averaging.** Each of the 64×64 cells holds the share of failing dies in it, so a thin scratch on a large wafer no longer disappears.
- **Averaged weights** over the last training steps.

Tried without success: letting the model label 200,000 of the unlabelled wafers and training on them as well (no difference beyond chance).

### Training History
![Training History](img/Training_history.png)

---

## 🏗️ Model Architecture

The first model, from `main.ipynb`:

```python
Sequential Model:
├── Input (96 x 96 x 3)
├── Conv2D (32 filters, 5×5)
├── MaxPooling2D (2×2)
├── Conv2D (64 filters, 3×3)
├── MaxPooling2D (2×2)
├── Conv2D (128 filters, 3×3)
├── MaxPooling2D (2×2)
├── Conv2D (256 filters, 3×3)
├── MaxPooling2D (2×2)
├── Flatten
├── Dense (128 units)
├── Dropout (0.5)
└── Dense (8 units, softmax)
```

**Key Features:**
- Input shape: 96×96×3 
- Activation: ReLU for hidden layers, Softmax for output
- Optimizer: Adam
- Loss function: Categorical Crossentropy

The second model (PyTorch, `tools/train.py`): two 64×64 maps as input (the shares of passing and of failing dies), four pairs of 3×3 convolutions (32, 64, 96, and 160 filters, with batch normalisation and ReLU) with 2×2 max pooling between the pairs, then the average of every feature map, dropout (0.3), and 9 outputs. It is trained with AdamW, a one-cycle learning rate, slightly softened labels, and class sampling by the square root of their frequency.

* **Note on Input Size**:  While the exploratory phase and initial training (as seen in `main.ipynb`) experimented with **64x64** resolution for efficiency, the first model's final architecture has been optimized for **96x96** resolution to capture finer details of defect patterns.

---

## 🚀 Usage

### Running the Notebook

1. **Start Jupyter Notebook**
```bash
jupyter notebook
```

2. **Open `main.ipynb`**

3. **Run all cells** or execute step-by-step:

### Training the second model

```bash
python tools/train.py prepare         # once: read the dataset
python tools/train.py train           # about 25 minutes on an Apple M4
python tools/train.py test            # the numbers above
python tools/export_weights.py        # the network of the page
python tools/pick_real_wafers.py      # the real wafers of the page
```

### Quick Start Example

```python
import numpy as np
from tensorflow.keras.models import load_model

# Load the trained model

# Option 1: Load the modern Keras format (Recommended)
model = load_model('model/wafer_defect_model.keras')

# Option 2: Load the legacy H5 format
# model = load_model('model/wafer_defect_model.h5')

# Predict on new wafer map
prediction = model.predict(preprocessed_wafer_map)
defect_class = np.argmax(prediction)
```

---

## 📁 Project Structure

```
Semiconductor_Project/
├── main.ipynb              # Main analysis notebook
├── main.html               # For easy access
├── LICENSE                 # MIT License
├── requirements.txt        # Python dependencies
├── .gitignore              # Git ignore rules
├── README.md               # This file
├── img/                    # Visualization images
│   ├── Defect_distribution.png
│   ├── Defect_size.png
│   ├── Resize_example.png
│   ├── Training_history.png
│   ├── Original_CM.png
│   ├── Second_CM.png
│   └── Final_CM.png
├── playground.html         # Try the network in the browser
├── web/                    # Scripts, weights and wafers of that page
├── tools/                  # Train the second model, export it for the page
├── model/ 
│   ├── wafer_defect_model.h5
│   ├── wafer_defect_model.keras
│   ├── wafer_defect_model_v2.pt
│   └── wafer_defect_model_v2.json  # Its test results
└── data/
    └── LSWMD.pkl           # Dataset (not tracked in git)
```

---

## 🙏 Acknowledgments

- Dataset: [WM811K Wafer Map Dataset](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map)
- Inspired by semiconductor manufacturing quality control practices
- Built with TensorFlow/Keras/Antigravity/Gemini

---

## License

This project is open-source and available under the [MIT License](LICENSE).

---

**Author**: Jason Huang  
**Focus**: Semiconductor Manufacturing Quality Control, Machine Learning, Data Analysis
