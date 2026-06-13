# 🚀 Load-Aware Anomaly Detection for Industry 4.0

> **A novel load-conditioned cross-sensor anomaly detection framework for predictive maintenance of industrial rotating machinery.**

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Anomaly%20Detection-green)
![Industry 4.0](https://img.shields.io/badge/Industry-4.0-orange)
![Status](https://img.shields.io/badge/Status-Research%20Project-success)

---

## 📌 Overview

Industrial gearboxes are critical assets in manufacturing systems. Unexpected failures can lead to expensive downtime and safety risks.

This project proposes a **Load-Conditioned Cross-Sensor Contradiction Engine (CSE)** that combines:

* Feature-based Autoencoder
* Load-aware Correlation Baseline Grid (CBG)
* Cross-sensor Contradiction Scoring
* Explainable AI
* Real-time Streaming Simulation

The framework detects gearbox faults while reducing false alarms and providing interpretable maintenance recommendations.

---

## 🎯 Objectives

* Detect gearbox faults before catastrophic failure.
* Reduce false positive maintenance alerts.
* Incorporate operating load into anomaly detection.
* Explain which sensor pair is responsible for the detected anomaly.
* Support real-time industrial deployment.

---

## 🏭 Dataset

**Dataset:** SpectraQuest Gearbox Fault Detection Dataset

### Dataset Characteristics

| Property          | Value                       |
| ----------------- | --------------------------- |
| Equipment         | Industrial Gearbox          |
| Fault Type        | Broken / Cracked Gear Tooth |
| Sensors           | 4 Accelerometers            |
| Speed             | 30 Hz                       |
| Load Levels       | 0% – 90%                    |
| Files             | 20                          |
| Windows Generated | 15,769                      |
| Healthy Windows   | 7,926                       |
| Broken Windows    | 7,843                       |

---

## ⚙️ Methodology

### Step 1: Data Loading

* Load raw vibration signals
* Validate data integrity
* Organize healthy and faulty samples

### Step 2: Exploratory Data Analysis

* Time-domain analysis
* FFT analysis
* Power Spectral Density
* Cross-sensor correlation analysis

### Step 3: Feature Extraction

Sliding window approach:

* Window Size: 256
* Stride: 128

Extracted features:

### Time Domain

* RMS
* Peak-to-Peak
* Crest Factor
* Kurtosis
* Skewness
* Standard Deviation

### Frequency Domain

* Spectral Centroid
* Low Band Energy Ratio
* High Band Energy Ratio

Total Features:

**36 features per window**

---

## 🧠 Proposed Architecture

### Baseline

Feature-Based Autoencoder

* Trained only on healthy samples
* Learns normal operating behavior
* Reconstruction error used as anomaly score

### Novel Component 1

### Correlation Baseline Grid (CBG)

* Load-aware baseline
* 6 sensor pairs
* 10 operating loads
* Built using healthy data only

### Novel Component 2

### Contradiction Score Engine (CSE)

Measures the difference between:

Expected Sensor Correlation

vs

Observed Sensor Correlation

Weighted contradiction scores are fused with Autoencoder reconstruction error.

### Novel Component 3

### Explainability Module

Provides:

* Dominant contradictory sensor pair
* Fault category
* Operating load
* Maintenance recommendation

### Novel Component 4

### Gated EMA Adaptive Baseline

* Supports long-term deployment
* Adapts to operational drift
* Prevents anomaly contamination

---

## 🔄 Project Pipeline

```
Raw Sensor Data
        │
        ▼
Data Loading
        │
        ▼
EDA & Correlation Analysis
        │
        ▼
Sliding Window Feature Extraction
        │
        ▼
Feature Autoencoder
        │
        ├──────────────┐
        ▼              │
Correlation Baseline Grid
        │              │
        ▼              ▼
Contradiction Score Engine
        │
        ▼
Score Fusion
        │
        ▼
Explainability Engine
        │
        ▼
Real-Time Fault Detection
```

---

## 📊 Experimental Results

| Method                 | Accuracy   | F1 Score   | FPR       |
| ---------------------- | ---------- | ---------- | --------- |
| Isolation Forest       | 29.87%     | 28.24%     | 4.48%     |
| Feature Autoencoder    | 99.19%     | 99.52%     | 4.48%     |
| Contradiction Only     | 81.68%     | 87.71%     | 3.09%     |
| CBG + AE (α = 0.5)     | 95.51%     | 97.25%     | 3.47%     |
| **CBG + AE (α = 0.7)** | **98.65%** | **99.19%** | **3.53%** |

### Key Achievements

* 99.19% F1 Score
* 21.2% reduction in false alarms
* Load-aware anomaly detection
* Cross-sensor explainability
* Real-time deployment capability

---

## 📁 Repository Structure

```
Load-Aware-Anomaly-Detection/
│
├── Figures/
├── Notebooks/
├── Readme/
├── Utils/
├── .gitignore
└── README.md
```

---

## 💻 Technologies Used

* Python
* NumPy
* Pandas
* Matplotlib
* Scikit-learn
* TensorFlow / Keras
* Jupyter Notebook

---

## 🔬 Research Contributions

* Load-aware Correlation Baseline Grid
* Cross-Sensor Contradiction Score Engine
* Explainable Predictive Maintenance
* Adaptive EMA Baseline Updating
* Streaming-compatible Anomaly Detection

---

## 🚀 Future Work

* Variable-speed machinery support
* Edge AI deployment
* Digital Twin integration
* Multi-fault classification
* Online adaptive learning

---

## 👨‍💻 Author

**Saurabh S. Sankhla**

M.Tech Computer Science & Engineering (AI & ML)

Vellore Institute of Technology

---

## 📜 License

This project is intended for academic and research purposes.
