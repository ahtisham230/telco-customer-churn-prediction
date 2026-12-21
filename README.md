# Telco Customer Churn Prediction

End-to-end baseline machine learning pipeline in Google Colab (`churn_prediction.ipynb`) built on `WA_Fn-UseC_-Telco-Customer-Churn.csv`.

## Dataset & Preprocessing
- **Raw dataset:** 7,043 rows × 21 columns
- **Cleaned & encoded dataset:** 7,032 rows × 31 features (`TotalCharges` coerced to numeric with blank/missing rows dropped, `customerID` removed, `Churn` mapped to `0`/`1`, and categorical features one-hot encoded with `drop_first=True`)
- **Train/test split:** 80% train / 20% test (`random_state=42`)
- **Feature scaling:** Applied `StandardScaler` before fitting Logistic Regression to resolve convergence warnings

## Model Comparison

| Model | Accuracy | Churn Precision (1) | Churn Recall (1) | Churn F1 (1) |
| --- | --- | --- | --- | --- |
| Logistic Regression (Scaled) | `0.787491` | `0.620579` | `0.516043` | `0.563504` |
| Random Forest | `0.785359` | `0.626761` | `0.475936` | `0.541033` |

## Diagnostics & Key Findings
- **Visualizations:** Churn distribution, `MonthlyCharges` vs. `Churn` box plot, Logistic Regression confusion matrix, and Random Forest top-10 feature importances.
- **Takeaway:** Both baseline models achieve **~79% accuracy**, with Scaled Logistic Regression slightly ahead on churn recall (`0.516043` vs. `0.475936`) and F1 (`0.563504` vs. `0.541033`).

## Files
- `churn_prediction.ipynb` — Complete Colab notebook with code, outputs, and charts
- `WA_Fn-UseC_-Telco-Customer-Churn.csv` — Dataset used for training and evaluation

## Next Steps (v2)
- Evaluate ROC-AUC alongside precision, recall, and F1.
- Test `class_weight="balanced"` or tune the decision threshold to catch more churners.
