# 🌦️ Weather Condition Prediction System

Predicts **Rain / No Rain** for a day from temperature, humidity, wind speed and
atmospheric pressure, using a **Decision Tree** classifier (scikit-learn), with a
**Streamlit** user interface.

*Artificial Intelligence and Neural Network Lab Project*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rubelmahamud/weather-condition-prediction-system/blob/main/Weather_Condition_Prediction.ipynb)

**Live app:** _add the Streamlit Cloud link here after deploying_

## Dataset
[Weather Data Bangladesh (Kaggle)](https://www.kaggle.com/datasets/apurboshahidshawon/weatherdatabangladesh)
— 3,271 daily records (`data_raw/Weather_Data.csv`).

## Model results (test set)
| Metric | Baseline tree | Tuned tree (GridSearchCV) |
|---|---|---|
| Accuracy | 0.742 | **0.762** |
| Precision (Rain) | 0.503 | **0.538** |
| Recall (Rain) | 0.547 | **0.582** |
| F1-score (Rain) | 0.524 | **0.559** |
| ROC-AUC | 0.679 | **0.789** |

Best parameters: `criterion=entropy, max_depth=4, min_samples_leaf=10, class_weight=balanced`.

## The app
- **Predict** – enter the weather values (or pick an example day) and get Rain / No Rain,
  the rain probability, and the decision-tree rules that led to the answer.
- **Dataset** – data sample, rainy days by month, dry vs rainy averages, feature histograms.
- **Model performance** – metrics, confusion matrix, feature importance, depth analysis,
  ROC curve and the tree diagram.

## Project structure
```
Weather_Condition_Prediction.ipynb   Google Colab notebook (full workflow, step by step)
app.py                     Streamlit user interface
weather_decision_tree.py   Training script (preprocessing, EDA, training, tuning, evaluation)
make_workflow_diagram.py   Draws the workflow figure
data_raw/                  Dataset (CSV)
models/                    Trained model (weather_dt_model.joblib)
results/                   Metrics and reports
figures/                   Graphs used in the report
```

## Run in Google Colab
Click the **Open in Colab** badge above, then *Runtime → Run all*. The dataset is loaded directly from this repository.

## Run locally
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python weather_decision_tree.py  # optional: retrain the model
streamlit run app.py
```
