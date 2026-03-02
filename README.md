# 🎙️ SHL Labs — Audio Grammar Scoring Engine

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?style=for-the-badge&logo=python"/>
  <img src="https://img.shields.io/badge/scikit--learn-ML-orange?style=for-the-badge&logo=scikit-learn"/>
  <img src="https://img.shields.io/badge/librosa-Audio-green?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Streamlit-UI-red?style=for-the-badge&logo=streamlit"/>
  <img src="https://img.shields.io/badge/Kaggle-Competition-blue?style=for-the-badge&logo=kaggle"/>
</p>

---

## 📌 Table of Contents
- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Grammar Score Rubric](#grammar-score-rubric)
- [My Approach](#my-approach)
- [Pipeline Architecture](#pipeline-architecture)
- [Features Extracted](#features-extracted)
- [Model Selection](#model-selection)
- [Results](#results)
- [Visualizations](#visualizations)
- [Web Application](#web-application)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)
- [Tech Stack](#tech-stack)
- [Submission Requirements](#submission-requirements)
- [Author](#author)

---

## Overview

This project was built for the **SHL Labs Audio Grammar Scoring 
Challenge** hosted on Kaggle.

> *"Can machines evaluate spoken grammar like humans?"*

The goal is to build a **Grammar Scoring Engine** that:
- Takes a `.wav` audio file of spoken English as input
- Automatically predicts a **grammar score from 1 to 5**
- Mimics how a human examiner rates spoken English grammar

This is a **regression problem** where the model outputs a 
continuous score between 1.0 and 5.0.

---

## Problem Statement

**Input:**  Raw `.wav` audio file (45–60 seconds of spoken English)  
**Output:** Grammar score (continuous float between 1.0 and 5.0)  
**Metric:** Pearson Correlation + RMSE (lower RMSE = better)

Human evaluators rate spoken English grammar using a 
**MOS Likert Scale** from 1 to 5. The challenge is to build 
a model that replicates this human judgment automatically.

---

## Dataset

| Split | Files | Has Labels |
|-------|-------|------------|
| Training | 409 `.wav` audio files | ✅ Yes (scores 1–5) |
| Testing | 197 `.wav` audio files | ❌ No (to predict) |

**Audio Properties:**
- Format: `.wav`
- Duration: 45–60 seconds per file
- Content: Spoken English responses
- Labels: MOS Likert Grammar Scores (1–5)

**CSV Files:**
- `train.csv` → filename + label columns
- `test.csv` → filename column only

---

## Grammar Score Rubric

| Score | Grade | Description |
|-------|-------|-------------|
| 1 ⭐ | Very Poor | Struggles with sentence structure and syntax. Displays limited control over simple grammatical structures and memorized sentence patterns |
| 2 ⭐⭐ | Poor | Limited understanding of sentence structure and syntax. Consistently makes basic sentence structure and grammatical mistakes. May leave sentences incomplete |
| 3 ⭐⭐⭐ | Average | Demonstrates a decent grasp of sentence structure but makes errors in grammatical structure, or shows decent grasp of grammatical structure but makes errors in sentence syntax |
| 4 ⭐⭐⭐⭐ | Good | Displays strong understanding of sentence structure and syntax. Consistently shows good control of grammar. Occasional minor errors that do not cause misunderstanding |
| 5 ⭐⭐⭐⭐⭐ | Excellent | Showcases high grammatical accuracy and adept control of complex grammar. Uses grammar accurately and effectively, seldom making noticeable mistakes |

---

## My Approach

### Overview
I took a **feature engineering + traditional ML** approach:

1. **Audio Feature Extraction** using librosa
   - Extract 36 meaningful acoustic features per audio file
   - Features capture voice texture, fluency, energy patterns

2. **Model Training** using scikit-learn
   - Tested 3 regression models
   - Used 5-fold cross-validation for fair comparison
   - Selected Random Forest as best performing model

3. **Hyperparameter Tuning** using RandomizedSearchCV
   - Searched 20 random parameter combinations
   - Found optimal configuration for best RMSE

4. **Web Application** using Streamlit
   - Built interactive UI for real-time scoring
   - Supports single file and batch processing

### Why Acoustic Features?
Raw audio files cannot be fed directly into ML models.
We need to convert audio into numerical representations.
Acoustic features like MFCCs capture the most important
properties of speech for grammar evaluation:
- **How fluent** the speech sounds
- **How consistent** the energy is
- **How natural** the speaking pace is
- **How much** of the audio is actual speech

---

## Pipeline Architecture
```
Raw .wav Audio File (45–60 seconds)
              ↓
    librosa.load(sr=16000)
              ↓
┌─────────────────────────────────────┐
│       Feature Extraction            │
│                                     │
│  MFCCs           → 26 features      │
│  Spectral        → 3  features      │
│  Zero Cross Rate → 2  features      │
│  RMS Energy      → 2  features      │
│  Tempo           → 1  feature       │
│  Mel Spectrogram → 2  features      │
│  Duration        → 1  feature       │
│  Speech Ratio    → 1  feature       │
│                                     │
│  Total: 36 numerical features       │
└─────────────────────────────────────┘
              ↓
    StandardScaler (normalize)
              ↓
    RandomizedSearchCV
    (tune hyperparameters)
              ↓
    Random Forest Regressor
    • 500 decision trees
    • max_depth = 20
    • max_features = sqrt
              ↓
    np.clip(predictions, 1, 5)
              ↓
    Grammar Score Output ✅
```

---

## Features Extracted

| Feature | Count | What It Captures |
|---------|-------|-----------------|
| **MFCCs** (mean + std) | 26 | Voice texture, tone, vocal tract shape — gold standard for speech |
| **Spectral Centroid** | 1 | Center of mass of frequency spectrum — brightness of sound |
| **Spectral Rolloff** | 1 | Frequency below which 85% of energy is contained |
| **Spectral Bandwidth** | 1 | Spread of frequency spectrum |
| **Zero Crossing Rate** (mean + std) | 2 | How often signal crosses zero — voiced vs unvoiced sounds |
| **RMS Energy** (mean + std) | 2 | Loudness and consistency — confident speakers more consistent |
| **Tempo** | 1 | Speaking rate — natural pace correlates with fluency |
| **Mel Spectrogram** (mean + std) | 2 | Overall frequency distribution on mel scale |
| **Duration** | 1 | Total length of audio in seconds |
| **Speech Ratio** | 1 | Proportion of audio that is speech vs silence |
| **Total** | **36** | |

---

## Model Selection

Three models were compared using **5-fold cross-validation**:

| Model | CV RMSE | Notes |
|-------|---------|-------|
| Ridge Regression | Higher | Linear — too simple for this task |
| Gradient Boosting | Higher | Sequential trees — slower training |
| **Random Forest** | **0.7014 ✅** | **Best — ensemble of parallel trees** |

### Why Random Forest Won?
- Handles non-linear relationships between features and scores
- Robust to outliers in the feature values
- Works well with small datasets (only 409 samples)
- Provides feature importance out of the box
- Less prone to overfitting than single decision trees

### Best Hyperparameters Found

| Parameter | Value | Meaning |
|-----------|-------|---------|
| `n_estimators` | 500 | Number of trees in forest |
| `max_depth` | 20 | Maximum depth of each tree |
| `max_features` | sqrt | Features considered at each split |
| `min_samples_split` | 2 | Minimum samples to split a node |
| `min_samples_leaf` | 1 | Minimum samples at each leaf |

---

## Results

| Metric | Value |
|--------|-------|
| **Algorithm** | Random Forest Regressor |
| **Cross-Validation RMSE** | 0.7014 |
| **Validation Method** | 5-fold cross-validation |
| **Training Samples** | 409 audio files |
| **Test Predictions** | 197 audio files |
| **Total Features** | 36 acoustic features |
| **Hyperparameter Tuning** | RandomizedSearchCV (20 iterations) |

> Training RMSE is included in the notebook (Cell 17) 
> as required by the competition.

---

## Visualizations

### 1. Score Distribution (EDA)
![Score Distribution](score_distribution.png)
> Shows how grammar scores are distributed across training data

### 2. Sample Audio Analysis
![Audio Visualization](sample_audio_viz.png)
> Waveform, Mel Spectrogram and MFCCs of a sample audio file

### 3. Feature Correlation
![Feature Correlation](feature_correlation.png)
> Top 20 acoustic features most correlated with grammar score

### 4. Model Evaluation
![Evaluation Plots](evaluation_plots.png)
> Actual vs Predicted scatter plot, Residuals distribution, 
> and Top 15 Feature Importances

---

## Web Application

Built an interactive **Streamlit web app** to demonstrate 
the model in real time.

### Features

**🎤 Single Audio Scoring Tab**
- Upload any `.wav` audio file
- Listen to audio with built-in player
- Get instant predicted grammar score
- View score grade and rubric description
- See waveform and mel spectrogram
- View key acoustic feature metrics

**📂 Batch Scoring Tab**
- Upload multiple `.wav` files at once
- Score all files simultaneously
- View results in interactive table
- See score distribution chart
- Download all results as CSV

### How to Launch
```bash
streamlit run app.py
```
Open **http://localhost:8501** in your browser

---

## Project Structure
```
shl-audio-grammar-scoring-challenge/
│
├── 📓 grammar_scoring.ipynb      ← Complete solution notebook
│                                    with documentation and report
│
├── 🐍 app.py                     ← Streamlit web application
│
├── 📊 submission.csv             ← Final predictions for 197 files
│
├── 🤖 model.pkl                  ← Saved trained Random Forest
├── ⚖️  scaler.pkl                ← Saved fitted StandardScaler
│
├── 📈 train_acoustic_features.csv ← 36 features for 409 train files
├── 📈 test_acoustic_features.csv  ← 36 features for 197 test files
│
├── 🖼️ evaluation_plots.png       ← Model evaluation charts
├── 🖼️ score_distribution.png     ← EDA score distribution
├── 🖼️ sample_audio_viz.png       ← Sample audio visualizations
├── 🖼️ feature_correlation.png    ← Feature correlation analysis
│
└── 📄 README.md                  ← This file
```

---

## How to Run

### Prerequisites
```bash
Python 3.8+
```

### 1. Clone Repository
```bash
git clone https://github.com/YOUR_USERNAME/shl-audio-grammar-scoring-challenge.git
cd shl-audio-grammar-scoring-challenge
```

### 2. Install Dependencies
```bash
pip install librosa scikit-learn pandas numpy
pip install matplotlib seaborn scipy streamlit tqdm
```

### 3. Run Complete Notebook
```bash
jupyter notebook grammar_scoring.ipynb
```
Run all cells top to bottom

### 4. Launch Web UI
```bash
streamlit run app.py
```

---

## Tech Stack

| Technology | Version | Purpose |
|------------|---------|---------|
| Python | 3.12 | Core programming language |
| librosa | Latest | Audio loading and feature extraction |
| scikit-learn | Latest | ML models, scaling, cross-validation |
| pandas | Latest | CSV loading and data manipulation |
| numpy | Latest | Numerical computations |
| matplotlib | Latest | Plotting and visualizations |
| seaborn | Latest | Statistical visualizations |
| scipy | Latest | Pearson correlation metric |
| streamlit | Latest | Interactive web UI |
| tqdm | Latest | Progress bars |
| pickle | Built-in | Save and load model |

---

## Submission Requirements

| Requirement | Status | Where |
|-------------|--------|-------|
| Jupyter Notebook with documented code | ✅ | `grammar_scoring.ipynb` |
| Comments on every code cell | ✅ | Throughout notebook |
| Brief report explaining approach | ✅ | Markdown cells in notebook |
| Preprocessing steps explained | ✅ | Cells 3–4 |
| Pipeline architecture described | ✅ | Markdown cells |
| Evaluation results included | ✅ | Cell 17–18 |
| **Training RMSE (COMPULSORY)** | ✅ | **Cell 17** |
| Visualizations added | ✅ | Cells 5, 6, 11, 15 |
| Streamlit UI | ✅ | `app.py` |
| submission.csv | ✅ | Root directory |

---

## Evaluation Criteria Met

| Criteria | How I Addressed It |
|----------|--------------------|
| ✅ **Correctness** | Model predicts valid 1–5 scores, verified format |
| ✅ **Code Quality** | Every cell has detailed comments and documentation |
| ✅ **Performance** | CV RMSE=0.7014, tuned with RandomizedSearchCV |
| ✅ **Interpretability** | 4 visualizations + feature importance + rubric descriptions |

---

## Author

**Meghashri M H**

- 🐙 GitHub: Meghashrimh26(https://github.com/Meghashrimh26)
- 💼 LinkedIn: Meghashri M H(https://www.linkedin.com/in/meghashri-m-h/)
- 📧 Email: megashrimh@gmail.com

---

## 📄 License

MIT License 

---

<p align="center">
  Built with ❤️ for SHL Labs Audio Grammar Scoring Engine
</p>
