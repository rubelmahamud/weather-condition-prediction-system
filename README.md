# 🌦️ Weather Condition Prediction System

Predicts **Rain / No Rain** for a day from temperature, humidity, wind speed and
atmospheric pressure, using a **Decision Tree** classifier (scikit-learn), with a
**Streamlit** user interface.

*Artificial Intelligence and Neural Network Lab Project*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rubelmahamud/weather-condition-prediction-system/blob/main/Weather_Condition_Prediction.ipynb)

**🚀 Live app:** https://weather-condition-prediction-system-cgkvwc8ambw3emtnpguc2q.streamlit.app/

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
- **🔮 Predict** – move the sliders (or load a real rainy / dry day) and the prediction,
  rain probability gauge and the decision-tree path update live.
- **🧠 How it works** – project workflow, how a decision tree decides, why these features.
- **📊 Dataset insights** – rainy days by month, class balance, rainy vs dry feature histograms.
- **📈 Model performance** – metrics vs baseline, confusion matrix, feature importance,
  baseline vs tuned comparison, depth (overfitting) analysis and ROC curve.

## Screenshots
| Rain prediction | No Rain prediction |
|---|---|
| ![Rain](docs/screenshots/app_rain.png) | ![No Rain](docs/screenshots/app_norain.png) |
| **How it works** | **Model performance** |
| ![How it works](docs/screenshots/app_how.png) | ![Performance](docs/screenshots/app_performance.png) |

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
