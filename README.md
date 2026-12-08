# Fuzzy-SOM-RoughSets-Benchmark

Comparative benchmark of three methods of different nature—**Fuzzy k-NN**, **Self-Organizing Maps (SOM)**, and **Variable Precision Rough Sets**—on the *Predict Students' Dropout and Academic Success* dataset (UCI 697), developed for the **Advanced Methods in Data Analysis (AMDA)** course (Report 2).

## Dataset & Experimental Setup
- **Dataset:** `students_dropout.csv` — 4,424 students, 34 attributes, 3 target classes:
  - `Graduate`: 2,209 (49.9%)
  - `Dropout`: 1,421 (32.1%)
  - `Enrolled`: 794 (17.9%)
- **Split:** Stratified 80/20 train/test split (`seed = 42`) — 3,539 training students and 885 test students, shared across all models (`results/split.csv`).
- **Model selection:** Grid search with 3-fold stratified cross-validation on the training set.
- **Metrics:** Accuracy, F1 macro, G-mean, plus per-class F1 and Recall.

## Test Set Results (885 students)

| Method | Tuned Hyperparameters | Accuracy | F1 macro | G-mean | F1 Dropout | F1 Enrolled | F1 Graduate |
|---|---|---:|---:|---:|---:|---:|---:|
| **Fuzzy k-NN** (Keller et al.) | `k = 3` | 0.706 | 0.619 | 0.549 | 0.717 | 0.346 | 0.795 |
| **SOM** (Kohonen / `MiniSom`) | `20x20` grid | 0.661 | 0.533 | 0.392 | 0.685 | 0.157 | 0.756 |
| **Rough Sets** (Pawlak / Ziarko) | `8` intervals, max reduct size `2` (13 rules) | **0.718** | **0.643** | **0.601** | 0.702 | **0.396** | **0.831** |

## Key Findings
- **Rough Sets** achieved the best overall scores (Accuracy `0.718`, F1 macro `0.643`, G-mean `0.601`), obtaining the highest recall on the minority `Enrolled` class (`0.384`) using a compact 2-attribute reduct (`Curricular units 2nd sem (approved)` and `Nacionality`).
- **Fuzzy k-NN** ranked a close second (`0.619` F1 macro) and outputs continuous class membership degrees that reflect prediction confidence.
- **SOM** had lower classification performance (`0.533` F1 macro) because `Enrolled` overlaps heavily between `Dropout` and `Graduate`, but provides an unsupervised 2D topology map and component planes revealing student profiles (including the cluster of students with empty semester records).
- Across all three methods, `Curricular units 2nd sem (approved)` is the strongest signal, while `Enrolled` remains the hardest class to separate.

## Repository Structure
- `00_data_exploration.ipynb` — Exploratory data analysis and creation of the shared 80/20 split
- `01_fuzzy_knn.ipynb` — Fuzzy k-Nearest Neighbours tuning, evaluation, and membership analysis
- `02_som.ipynb` — Self-Organizing Map (`MiniSom`) training, map visualization, and component planes
- `03_rough_sets.ipynb` — Discretization, variable-precision rough approximations, reducts, and rule evaluation
- `04_comparison.ipynb` — Quantitative and qualitative comparison across all three methods
- `common.py` — Shared data loading, preprocessing (`encode_for_distance`), split loading, and metrics
- `data/` — Dataset (`students_dropout.csv`)
- `results/` — Saved evaluation tables (`.csv`) and figures (`.png`)
