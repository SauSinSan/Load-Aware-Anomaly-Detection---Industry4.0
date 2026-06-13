# 🔧 Predictive Maintenance Project — Complete Study Guide

> **Your review is tomorrow. This guide covers every step of the project with deep intuition.**

---

## 🗂️ Project Overview

**Goal:** Automatically detect cracked/broken gears in a gearbox using vibration sensor data — *before the gear fails* — saving maintenance costs and preventing unplanned downtime.

**Core Innovation (Patent-worthy):** A novel "Contradiction Score Engine" that compares how different sensors *should* correlate under varying loads vs. how they *actually* correlate, flagging anomalies when sensors contradict each other.

---

## 📁 Project Structure

```
predictive_maintenance_project/
├── data/
│   ├── gearbox/
│   │   ├── healthy/     ← 10 files (h30hz0.txt → h30hz90.txt)
│   │   └── broken/      ← 10 files (b30hz0.txt → b30hz90.txt)
│   └── features/        ← Extracted feature CSVs
├── models/              ← Saved models, results, scalers
├── Figures/             ← All generated plots
├── Notebooks/           ← 14 Jupyter notebooks (the pipeline)
└── Utils/
    └── data_loader.py   ← Reusable loading functions
```

---

## 📊 The Dataset

| Property | Value |
|----------|-------|
| Equipment | Industrial gearbox |
| Condition | Healthy vs. Broken (cracked) gear |
| Speed | Fixed at 30 Hz |
| Load levels | 0%, 10%, 20%, ... 90% (10 levels) |
| Files | 10 healthy + 10 broken = 20 total |
| Sensors | 4 vibration accelerometers (a1, a2, a3, a4) |
| Samples/file | ~88,000–114,000 time-domain samples |

**File naming convention:**
- `h30hz0.txt` = **h**ealthy, **30hz** rotational speed, **0**% load
- `b30hz90.txt` = **b**roken, **30hz** speed, **90**% load

**Why multiple loads?** Load severely changes vibration patterns. A method that only works at one load level is useless in practice. This project explicitly handles load-dependence.

---

## 🔬 Notebook-by-Notebook Breakdown

---

### NB01: Data Loading & Understanding

**What it does:** Loads and inspects raw data. No model training.

**Key findings:**
- Each `.txt` file = whitespace-separated multivariate time series
- Shape: `(~88,000, 4)` = ~88K timesteps × 4 sensors
- No missing values, all float64
- Data was verified to load correctly from both `healthy/` and `broken/` folders

**Intuition:** Think of each file as a long audio recording from 4 microphones mounted on a gearbox. We're looking for the "sound" of a broken tooth.

**Key code pattern:**
```python
df = pd.read_csv(filepath, header=None, sep=r'\s+', engine='python')
```

---

### NB02: Exploratory Data Analysis (EDA)

**What it does:** Deep visual analysis of the raw signals.

**Key analyses:**
1. **Time-domain plots** — Raw waveform for healthy vs. broken (NB02_6A)
2. **FFT/Frequency overlay** — Shows frequency peaks at different loads (NB02_6A, 6B)
3. **Power Spectral Density (PSD)** — Energy distribution across frequencies
4. **Cross-sensor correlation heatmap** — How sensors correlate *with each other* (NB02_6C)
5. **CBG Preview** — Preview of the Correlation Baseline Grid (NB02_6E)

**Key insight from EDA:**
- Healthy gears show *consistent* cross-sensor correlations under the same load
- Broken gears show *inconsistent* correlations — sensors "disagree" with each other
- This cross-sensor disagreement is the **core signal** the system exploits

> [!IMPORTANT]
> The observation that broken sensors produce **contradicting inter-sensor correlations** is the foundational insight of the entire patent. Everything else builds on this.

---

### NB03: Windowed Feature Extraction

**What it does:** Converts raw ~88K-sample signals into a structured feature matrix for machine learning.

**Why windowing?**
- 88,000 raw samples cannot be fed directly into most models
- A sliding window creates many short segments → each becomes one data point

**Window parameters:**
| Parameter | Value | Meaning |
|-----------|-------|---------|
| Window size | 256 samples | ~2.6ms at 97,656 Hz sampling rate |
| Stride | 128 samples | 50% overlap between windows |
| Sensors | 4 | a1, a2, a3, a4 |
| Features/sensor | 9 | 6 time-domain + 3 frequency-domain |
| **Total features/window** | **36** | 9 × 4 sensors |

**Features extracted per sensor per window:**

*Time-domain (6):*
| Feature | What it captures |
|---------|-----------------|
| RMS | Overall signal energy ("loudness") |
| Peak-to-peak | Amplitude range |
| Crest factor | Impulsiveness (sharp spikes vs. smooth vibration) |
| Kurtosis | **Best fault indicator** — measures sharpness of peaks |
| Skewness | Signal asymmetry |
| Std deviation | Variability |

*Frequency-domain (3):*
| Feature | What it captures |
|---------|-----------------|
| Spectral centroid | "Center of gravity" of the spectrum |
| Low-band energy ratio | Energy in 0–5 kHz |
| High-band energy ratio | Energy above 5 kHz |

**Output:**
- ~15,769 windows total (7,926 healthy + 7,843 broken)
- Nearly balanced classes ✅
- Saved to `data/features/windowed_features.csv`

**Intuition:** Instead of analyzing one giant recording, we analyze hundreds of 256-sample "snapshots", each described by 36 numbers that summarize its vibration character.

---

### NB04a: Base Paper Autoencoder (Raw Signal AE)

**What it does:** Trains an Autoencoder **on raw 256-sample windows** (the baseline from the reference paper).

**What is an Autoencoder?**
- Neural network that learns to compress data and reconstruct it
- Trained ONLY on healthy data → learns "what normal looks like"
- At test time: healthy → low reconstruction error; broken → HIGH reconstruction error
- Threshold = mean + 2×std of healthy reconstruction errors

**Architecture:** Trained on flattened 256×4 = 1,024-dimensional input vectors.

**Saved as:** `models/autoencoder_best.keras` and `models/autoencoder_final.keras`

> [!NOTE]
> This is the "baseline from the paper" — the starting point before the novel contributions are added.

---

### NB04b: Feature-Based Autoencoder

**What it does:** Trains an Autoencoder on the **36 engineered features** (not raw signals).

**Why features instead of raw signals?**
- Features compress the signal into meaningful statistics
- Reduces dimensionality: 1,024 raw → 36 features
- More interpretable
- Often generalizes better

**Training protocol:**
- Train set: 80% of healthy windows
- Test set: 20% healthy + ALL broken windows
- StandardScaler normalization applied to features
- Threshold: mean + 2×std of healthy training errors

**Results (from NB05):**
- **Accuracy: 99.19%**
- **Precision: 99.10%**
- **Recall: 99.94%**
- **F1: 99.52%**
- FPR: 4.48%

**Saved as:** `models/autoencoder_features.keras`, `models/scaler.pkl`

---

### NB05: Baseline Evaluation

**What it does:** Compares Feature AE vs. classical methods.

**Methods compared:**
1. Feature AE (our approach)
2. Isolation Forest (classical anomaly detection)

**Results summary:**
| Method | F1 | FPR |
|--------|----|-----|
| Feature AE (threshold) | **99.52%** | 4.48% |
| Isolation Forest | 28.24% | 4.48% |

**Intuition:** The Isolation Forest fails because it doesn't understand that "healthy" data should be the reference — it treats any unusual cluster as an anomaly, regardless of direction.

---

### NB06: CBG (Correlation Baseline Grid) Construction

**What it does:** Builds the load-aware cross-sensor correlation baseline — the heart of the patent.

**What is the CBG?**
- A lookup table: for each *load level* (0%–90%), what is the *expected Pearson correlation* between each pair of sensors?
- Shape: `(6 pairs × 10 loads)` = 60 values

**Sensor pairs (6 total from 4 sensors):**
- a1-a2, a1-a3, a1-a4, a2-a3, a2-a4, a3-a4

**Why load-aware?**
- Under different loads, sensors naturally have different correlation patterns
- Without load correction, a normally correlated sensor pair might look anomalous just because the load changed
- **Key innovation:** The baseline adapts to current operating load → fewer false alarms

**How it's computed:**
1. Take all healthy windows for each load level
2. Compute Pearson correlation between every sensor pair
3. Average across all windows at that load
4. Store in CBG matrix

**Saved as:** `models/cbg.npy` and `models/cbg.csv`

---

### NB06b: EMA-Updated CBG (Extended)

**What it does:** Extends the static CBG to an **Exponential Moving Average (EMA)** version that adapts over time.

**Problem with static CBG:** If the equipment changes over months (wear, temperature, calibration drift), the static baseline becomes stale.

**Solution:** EMA-CBG continuously updates the baseline:
```
CBG_new = alpha × CBG_current + (1 - alpha) × new_observation
```

**Key experiments:**
- Alpha sensitivity testing: how fast should the baseline adapt?
- Convergence analysis: how quickly does EMA stabilize?
- Guard condition: don't update if current window is likely anomalous!

**Figures generated:** EMA convergence, alpha sensitivity, EMA vs. static comparison

---

### NB07: Contradiction Score Engine (Patent Component 2)

**What it does:** The **core patent algorithm** — detects faults by measuring how much sensors "contradict" the expected baseline.

**Algorithm (per window):**

1. **Look up load** → get expected CBG correlations for that load level
2. **Compute observed** Pearson correlation for each sensor pair in this window
3. **Contradiction score** per pair:
   ```
   ContradictionScore(i,j) = |observed_corr(i,j) - expected_corr(i,j, load)|
   ```
4. **Weighted anomaly score** (weight by baseline correlation magnitude):
   ```
   AnomalyScore = Σ |baseline_corr(i,j)| × ContradictionScore(i,j)
   ```
5. **Alpha fusion** with AE reconstruction error:
   ```
   FinalScore = α × AE_error + (1-α) × AnomalyScore
   ```
6. **Threshold:** mean + 2×std of healthy training windows' final scores
7. **Flag** if FinalScore ≥ threshold

**Why weight by |baseline_corr|?**
- Pairs that are *strongly* correlated in baseline are more meaningful signals
- A pair that's naturally uncorrelated (baseline ~0) deviating isn't very informative
- A pair that was strongly correlated (baseline ~0.8) suddenly going to 0.1 is a big red flag

**Results for different alpha values:**
| Alpha | Accuracy | F1 | FPR | Tradeoff |
|-------|----------|----|-----|----------|
| Contradiction only | 81.68% | 87.71% | 3.09% | Best FPR, lowest recall |
| α=0.3 | 90.06% | 93.69% | 3.15% | More contradiction weight |
| α=0.5 | 95.51% | 97.25% | 3.47% | Balanced |
| **α=0.7** | **98.65%** | **99.19%** | **3.53%** | More AE weight, best F1 |

**Key patent claim:** The fused CBG+AE (α=0.7) achieves **lower FPR (3.53%) than pure AE (4.48%)** — meaning fewer false alarms in production!

---

### NB07b: Ablation Study & Alpha Tradeoff

**What it does:** Systematically tests the algorithm's components and hyperparameters.

**Ablation = removing components to prove each one adds value**

**Tests:**
- Contradiction score alone vs. AE alone vs. fused
- Alpha sweep across many values (not just 0.3, 0.5, 0.7)
- Per-load performance: does it work equally well at all loads?

**Saved:** `models/nb07b_ablation.csv`, `models/nb07b_alpha_sweep.csv`, `models/nb07b_per_load.csv`

---

### NB08: Explainability (Patent Component 3)

**What it does:** Goes beyond "fault detected" to explain **which sensor pair** is most contradictory and **at which load level**.

**Why this matters for maintenance:**
- "Fault detected at sensor pair a2-a4 under 70% load" → much more actionable than just "fault!"
- Maintenance engineer can inspect specific sensor placement area
- Maps contradiction patterns to fault categories

**Outputs:**
- Per-window explanation: which pair has highest contradiction?
- Heatmap of contradiction scores across pairs and loads
- Structured maintenance report format

**Saved:** `models/nb08_explainability_results.csv`

---

### NB08b: Explainability Fixes & Dominant Pairs

**What it does:** Refines the explainability output.

**Analysis:**
- Which sensor pair is *dominantly* most contradictory by load level?
- Fixes edge cases in explanation generation (NB08 had some broken heatmap issues)

**Saved:** `models/nb08b_dominant_pair_by_load.csv`

---

### NB09: Final Comparison

**What it does:** Creates the definitive comparison table across all methods.

**Full comparison table:**
| Method | Accuracy | Precision | Recall | F1 | FPR |
|--------|----------|-----------|--------|----|-----|
| Base AE (features) | 99.19% | 99.10% | 99.94% | 99.52% | 4.48% |
| Isolation Forest | 29.87% | 94.83% | 16.59% | 28.24% | 4.48% |
| Contradiction Only | 81.68% | 99.21% | 78.61% | 87.71% | 3.09% |
| CBG+AE (α=0.3) | 90.06% | 99.29% | 88.69% | 93.69% | 3.15% |
| CBG+AE (α=0.5) | 95.51% | 99.27% | 95.31% | 97.25% | 3.47% |
| **CBG+AE (α=0.7)** | **98.65%** | **99.28%** | **99.09%** | **99.19%** | **3.53%** |

**Patent evidence figure generated** (`nb09_patent_evidence.png`)

---

### NB09b: Streaming Simulation

**What it does:** Simulates real-world deployment — processes data as if arriving in real-time.

**Why this is important:**
- Lab testing with batch data is easy
- Real deployment processes one window at a time, in order, with no future information
- Tests that the algorithm works in a streaming/online setting

**Features:**
- Simulates data arriving chronologically
- Maintains running baseline statistics
- Generates maintenance log: when were alarms raised?

**Saved:**
- `models/nb09b_streaming_results.csv`
- `models/nb09b_maintenance_log.csv`

---

## 🏆 Key Results & Claims

### What the system achieves:
1. **99.19% F1** with the fused CBG+AE approach
2. **Lower false positive rate** (3.53%) than pure AE (4.48%) — fewer unnecessary maintenance shutdowns
3. **Explainability** — identifies *which* sensor pair is failing and *at which load*
4. **Load-aware** — unlike simple thresholds, adapts to operating conditions
5. **Streaming-compatible** — works in real-time deployment

### Why it's better than baselines:
| Baseline | Problem |
|----------|---------|
| Isolation Forest | Can't distinguish load-normal vs. fault patterns |
| Simple threshold | Not load-aware → too many false alarms at high loads |
| Single-sensor AE | Misses cross-sensor disagreements |

---

## 🧠 Key Concepts to Understand for Your Review

### 1. Why Cross-Sensor Correlation?
When one gear tooth breaks, it creates **asymmetric vibration**. Different sensors pick up different vibration patterns. In a healthy gearbox, sensors that are physically related should move *together* (correlated). A broken tooth causes one sensor to spike while others don't → **contradiction**.

### 2. Why Load-Aware Baseline?
Even in a healthy gearbox, sensors correlate *differently* under different loads. High load → stronger, more consistent vibrations → higher correlations. Low load → weaker signals → noisier correlations. If you compare 90%-load observations to a 0%-load baseline, you'll see apparent "contradictions" that aren't real faults. The CBG solves this.

### 3. How Alpha Balances AE + Contradiction:
- Low α (0.3) → more weight on contradiction score → sensitive to cross-sensor patterns
- High α (0.7) → more weight on AE error → sensitive to individual sensor anomalies
- Best in practice: α=0.7 because AE is very powerful, but the contradiction score adds precision to reduce false alarms

### 4. The Threshold Strategy:
`threshold = mean_healthy + 2 × std_healthy`
- Sets threshold at 2 standard deviations above the mean of healthy scores
- ~95% of healthy windows will be below this (Gaussian assumption)
- Only 5% of healthy windows will be falsely flagged → low FPR

### 5. Autoencoder Intuition:
- Trained **only on healthy data**
- Learns to compress and decompress the "signature of health"
- When fed a broken window: it can't reconstruct it well → high error
- Reconstruction error IS the anomaly score

---

## 🔑 Metrics Cheat Sheet

| Metric | Formula | What it means |
|--------|---------|---------------|
| **Accuracy** | (TP+TN)/(TP+TN+FP+FN) | Overall correctness |
| **Precision** | TP/(TP+FP) | When we say "broken", how often are we right? |
| **Recall** | TP/(TP+FN) | Of all broken gears, what fraction did we catch? |
| **F1** | 2×(P×R)/(P+R) | Harmonic mean of Precision and Recall |
| **FPR** | FP/(FP+TN) | False Alarm Rate — how often do we cry wolf? |

> [!TIP]
> For predictive maintenance, **low FPR matters most** — unnecessary maintenance shutdowns are expensive. High Recall matters too — missed faults are dangerous. F1 balances both.

---

## 📐 Technical Decisions & Rationale

| Decision | Rationale |
|----------|-----------|
| 256-sample window | Balances temporal resolution vs. statistical stability |
| 50% overlap (stride=128) | More data points, captures transitions between fault states |
| StandardScaler on features | AE works better with normalized inputs |
| Pearson correlation | Linear, interpretable, robust for vibration signals |
| Mean+2std threshold | Assumes Gaussian healthy distribution, ~5% FPR target |
| EMA alpha for baseline | Balances adaptability vs. robustness to transient noise |

---

## 🌊 Data Flow Summary

```
Raw .txt files (4 sensors × ~88K samples)
      ↓
[NB01] Load & verify
      ↓
[NB02] EDA → confirm cross-sensor patterns exist
      ↓
[NB03] Sliding window + feature extraction → (15,769 windows × 36 features)
      ↓
[NB04b] Train Feature AE on healthy windows only
      ↓
[NB05] Establish AE baseline performance (F1=99.52%)
      ↓
[NB06] Build CBG (6 pairs × 10 loads) from healthy data
      ↓
[NB07] Contradiction Score Engine: CBG + AE → fused scores
      ↓
[NB08] Explainability: which pair? which load?
      ↓
[NB09] Final comparison + patent evidence
      ↓
[NB09b] Streaming simulation → production-ready
```

---

## ❓ Likely Review Questions & Answers

**Q: Why did you use 4 sensors?**
A: The dataset provides 4 vibration accelerometers mounted in different directions. More importantly, having 4 sensors gives us C(4,2)=6 sensor pairs to compute cross-correlations, which is the basis of our contradiction score.

**Q: Why windowing instead of the full signal?**
A: The full signal (88K samples) is too long and contains non-stationarities. Short windows capture local statistics that change between healthy and broken states. The 256-sample window (at ~97 kHz sampling rate) spans several gear tooth meshings.

**Q: Why is Isolation Forest so bad here?**
A: Isolation Forest treats the entire feature space uniformly. It doesn't know that healthy features are "closer to center" and broken are "outliers". It arbitrarily isolates any unusual cluster. With load variations, it fails to distinguish load-induced feature shifts from genuine faults.

**Q: What is kurtosis and why is it the best fault indicator?**
A: Kurtosis measures the "tailedness" of the signal distribution — how "impulsive" or spiky it is. When a broken gear tooth passes, it creates a sharp mechanical impact. Healthy vibration is roughly gaussian (kurtosis ≈ 3) while broken gears show elevated kurtosis.

**Q: How do you handle the streaming (NB09b) scenario?**
A: In streaming mode, we process windows one at a time in chronological order. Th CBG is pre-built from healthy training data. The AE model is also pre-trained. For each new window: (1) extract features, (2) get AE reconstruction error, (3) look up CBG by load level, (4) compute contradiction score, (5) combine and compare to threshold. No future data is needed.

**Q: What's the significance of the α=0.7 result?**
A: At α=0.7, we weight AE reconstruction error (70%) more than contradiction score (30%). This gives the best F1 (99.19%) while also achieving lower FPR (3.53%) than pure AE baseline (4.48%). The contradiction score acts as a "second opinion" that reduces false alarms from the AE without hurting detection sensitivity.

---

## 📎 Files Reference

| File | Purpose |
|------|---------|
| `models/autoencoder_features.keras` | Feature-based AE model |
| `models/scaler.pkl` | StandardScaler for features |
| `models/cbg.npy` / `cbg.csv` | Static Correlation Baseline Grid |
| `models/cbg_ema.npy` / `cbg_ema.csv` | EMA-updated CBG |
| `models/full_comparison_table.csv` | All method comparisons |
| `models/nb07_fusion_results.csv` | Alpha fusion results |
| `models/nb08_explainability_results.csv` | Per-window explanations |
| `models/nb09b_maintenance_log.csv` | Streaming simulation alarm log |

Good luck with your review! 🎯
