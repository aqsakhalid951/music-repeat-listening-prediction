# Predictive Modeling of User Repeat-Listening Behavior

**Author:** Aqsa Khalid  
**Program:** BS Artificial Intelligence, COMSATS University Islamabad  

## Overview
A supervised binary classification project predicting whether a user will replay a music track within 30 days using the **KKBox Music Recommendation Challenge** dataset (`train.csv`, 500,000 interaction logs).

## Key Highlights
- **Leakage-Free Preprocessing:** Custom `LeakageFreeAudioFeatureBuilder` fits imputers, encodings, aggregations, and `StandardScaler` strictly on the training set (70% Train / 15% Val / 15% Test stratified split).
- **Feature Engineering:** 7 engineered features (`listener_total_streams`, `track_total_streams`, `listener_distinct_tracks`, `listener_exploration_ratio`, `ui_tab_idx`, `ui_screen_idx`, `stream_origin_idx`).
- **Imbalance & Threshold Tuning:** Evaluated `class_weight='balanced'` and threshold tuning ($\tau \in \{0.30, 0.40, 0.50, 0.60, 0.65, 0.75\}$). Best F1-score achieved at $\tau = 0.40$ (**0.8618**).

## Model Comparison (Validation Set, Threshold = 0.50)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Dummy Baseline | 0.7257 | 0.7257 | 1.0000 | 0.8411 | 0.5000 | 0.7257 |
| Logistic Regression | 0.7279 | 0.7346 | 0.9786 | 0.8392 | 0.6543 | 0.8160 |
| Decision Tree | 0.7748 | 0.8055 | 0.9092 | 0.8542 | 0.7541 | 0.8723 |
| K-Nearest Neighbors | 0.7613 | 0.8015 | 0.8921 | 0.8444 | 0.7095 | 0.8304 |
| **Random Forest (Best)** | **0.7836** | **0.8072** | **0.9220** | **0.8608** | **0.7653** | **0.8799** |
