# Water Quality Prediction and Analysis using AI & ML
**VOIS AICTE Batch 2 (2026–2027) – Major Project**

Classifies water samples as **potable (1)** or **non-potable (0)** from nine measurements (pH, Hardness, Solids, Chloramines, Sulfate, Conductivity, Organic Carbon, Trihalomethanes, Turbidity) using Logistic Regression, Decision Tree and Random Forest.

> ⚠️ **Disclaimer:** Educational project. Predictions are **not** a substitute for certified laboratory water testing and must not be used to decide whether water is safe to drink.

## Results (from the executed notebook, 656-sample stratified test set)
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.530 | 0.422 | 0.547 | 0.476 |
| Decision Tree | 0.608 | 0.498 | 0.395 | 0.440 |
| **Random Forest (best)** | **0.651** | **0.562** | **0.480** | **0.518** |

Always predicting "non-potable" gives 0.610 accuracy, so the gain is modest. The dataset has a weak relationship between features and label (all |correlation with Potability| < 0.04).

## Folder structure
```
Water_Quality_Prediction_Project/
├── dataset/water_potability.csv
├── notebooks/Water_Quality_Prediction.ipynb   <- full workflow (EDA, models, evaluation, prediction)
├── models/best_water_quality_model.pkl        <- joblib bundle: full pipeline (imputer + model) + metadata
├── outputs/  charts/  confusion_matrices/  model_comparison.png  results.json
├── src/prediction.py                          <- load model + predict one sample
├── requirements.txt
├── README.md
└── project_summary.txt
```

## How to run
1. Install Python 3.9+ and create a virtual environment (optional): `python -m venv venv && source venv/bin/activate` (Windows: `venv\Scripts\activate`)
2. `pip install -r requirements.txt`
3. Open the notebook: `cd notebooks && jupyter notebook Water_Quality_Prediction.ipynb`, then **Kernel → Restart & Run All**. Charts, confusion matrices, model, `results.json` and `project_summary.txt` are regenerated.
4. Try a prediction: from the project folder run `python src/prediction.py` (enter the 9 values; Enter = leave blank).

Or in Python:
```python
import sys; sys.path.append("src")
from prediction import predict_water_quality
predict_water_quality({"ph": 7.1, "Hardness": 195, "Solids": 21000, "Chloramines": 7.2, "Sulfate": None,
                       "Conductivity": 420, "Organic_carbon": 14, "Trihalomethanes": 66, "Turbidity": 3.9})
```

## Method summary
* **Cleaning:** duplicates checked (0); missing `ph`, `Sulfate`, `Trihalomethanes` handled by **median imputation inside the Pipeline** (fit on training data only → no leakage).
* **Split:** 80/20 stratified, `random_state=42`.
* **Models:** each is a scikit-learn Pipeline; scaling only for Logistic Regression; `class_weight="balanced"`; hyper-parameters tuned with 5-fold stratified CV on the training set (F1).
* **Selection:** highest test F1, tie-broken by the smaller precision–recall gap.

## Limitations
Small single-source dataset; labels not verified against official standards; weak feature–label signal; ~24% of Sulfate and ~15% of pH imputed; no microbiological or heavy-metal data; best model chosen on the test set (slightly optimistic); feature importance ≠ real-world safety.
