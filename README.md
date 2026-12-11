# CropSense — AI Crop Recommendation & Yield Prediction

A Flask web app that recommends the best crop for your soil and climate, predicts its yield, and explains each recommendation with SHAP and LIME.

**Live demo:** https://huggingface.co/spaces/DevanshChawla99/cropsense

![App](screenshot.png)

## Features

- **Crop recommendation.** Enter soil nutrients (N, P, K, pH) and climate (temperature, humidity, rainfall), and the model recommends one of 22 crops.
- **Yield prediction.** Enter state, season, crop year and area (hectares), and the app predicts yield in tons per hectare for the recommended crop.
- **Explainable AI.**
  - A SHAP waterfall plot shows how each input pushed the recommendation.
  - A LIME bar chart shows which feature ranges mattered most.
- **AI explanation.** A short, plain-language explanation of the result from Google Gemini, with Groq as a backup and a built-in offline summary if neither is available.

## Models & data

Both models were chosen by training several algorithms on an 80/20 train-test split and keeping the best one. All figures below come from the notebook outputs.

### 1. Crop recommendation (`crop_recommendation.ipynb`)

| | |
|---|---|
| Dataset | `datasets/data1.csv`: 2,200 samples, 7 features (N, P, K, temperature, humidity, pH, rainfall) |
| Classes | 22 crops, 100 samples each |
| Preprocessing | StandardScaler, LabelEncoder, stratified split (1,760 train / 440 test) |
| **Selected model** | **Gradient Boosting Classifier: 98.86% test accuracy** |

| Model | Test accuracy |
|---|---|
| Gradient Boosting | 98.86% |
| KNN | 97.95% |
| Logistic Regression | 97.27% |
| AdaBoost | 31.36% |

### 2. Yield prediction (`yield_model.ipynb`)

| | |
|---|---|
| Dataset | `datasets/data.csv` (49,999 rows) + `datasets/datafinal.csv` (19,689 rows), merged into 69,688 records, then 68,560 after cleaning |
| Coverage | 79 crops, 32 states, 6 seasons |
| Features | State, crop, season, crop year, area (label-encoded); target = yield (production / area) |
| Split | 54,848 train / 13,712 test |
| **Selected model** | **Random Forest Regressor: R² = 0.8897** (MAE 22.23, RMSE 328.16) |

| Model | R² | MAE | RMSE |
|---|---|---|---|
| Random Forest | 0.8897 | 22.23 | 328.16 |
| Decision Tree | 0.8210 | 25.94 | 418.12 |
| Gradient Boosting | 0.7874 | 52.70 | 455.68 |
| Linear Regression | 0.0321 | 216.31 | 972.22 |

The two datasets name crops differently, so `app.py` maps the recommended crop to its name in the yield data (for example, rice → paddy and chickpea → gram) before predicting yield.

## Tech stack

- **Language and web:** Python, Flask, HTML/CSS (Jinja templates)
- **Machine learning:** scikit-learn, pandas, NumPy
- **Explainability:** SHAP, LIME
- **Visualisation:** Matplotlib, Seaborn
- **AI explanations:** Google Gemini API, with Groq API as a backup
- **Hosting:** Hugging Face Spaces (live demo)

## Project structure

```
app.py                      Flask app: prediction, SHAP/LIME plots, AI explanation
crop_recommendation.ipynb   Trains and compares crop recommendation models
yield_model.ipynb           Trains and compares yield prediction models
templates/index.html        Web interface
datasets/
  data1.csv                 Crop recommendation data (soil + climate)
  data.csv, datafinal.csv   Crop yield data
models/
  crop_model.pkl            Gradient Boosting crop model
  crop_scaler.pkl           Feature scaler
  crop_label_encoder.pkl    Crop label encoder
  state_encoder.pkl         Encoders used by the yield model
  crop_encoder.pkl
  season_encoder.pkl
```

## Setup

```bash
git clone https://github.com/devanshchawla99/cropsense-ai.git
cd cropsense-ai

python -m venv venv
# Windows: venv\Scripts\activate
# macOS / Linux: source venv/bin/activate

pip install -r requirements.txt
```

Next, open `yield_model.ipynb` in Jupyter or VS Code and run all cells. This creates `models/yield_model.pkl`, which the app needs before it can start (see the note below).

Optional: to turn on AI explanations, create a `.env` file in the project folder:

```
GEMINI_API_KEY=your_gemini_key
GROQ_API_KEY=your_groq_key
```

Without these keys, the app shows a standard offline summary instead.

Then run:

```bash
python app.py
```

and open **http://localhost:5000** in your browser.

> **Note:** The trained yield model (`models/yield_model.pkl`) is not in this repo because it exceeds GitHub's file size limit. Run `yield_model.ipynb` to regenerate it into `models/`, or use the live demo.

## Disclaimer

This is an educational project. Its predictions come from historical datasets and should not replace advice from local agricultural experts.
