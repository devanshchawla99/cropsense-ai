from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import pickle
import requests
import shap
import lime
import lime.lime_tabular
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend — MUST be before pyplot import
import matplotlib.pyplot as plt
import os
import uuid
from difflib import get_close_matches
from dotenv import load_dotenv

# ── Load API keys from .env (never hard-code keys) ───────────────────────────
load_dotenv()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GROQ_API_KEY   = os.environ.get("GROQ_API_KEY", "")

# ── LLM fallback chain: tried top to bottom until one works ─────────────────
GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-flash-latest",
    "gemini-2.0-flash",
]
GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-120b",
    "llama-3.1-8b-instant",
]

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
GROQ_URL   = "https://api.groq.com/openai/v1/chat/completions"

app = Flask(__name__)

# ── Load all models ──────────────────────────────────────────────────────────
with open("models/crop_model.pkl", "rb") as f:
    crop_model = pickle.load(f)
with open("models/crop_scaler.pkl", "rb") as f:
    crop_scaler = pickle.load(f)
with open("models/crop_label_encoder.pkl", "rb") as f:
    crop_label_encoder = pickle.load(f)
with open("models/yield_model.pkl", "rb") as f:
    yield_model = pickle.load(f)
with open("models/state_encoder.pkl", "rb") as f:
    state_encoder = pickle.load(f)
with open("models/crop_encoder.pkl", "rb") as f:
    crop_encoder = pickle.load(f)
with open("models/season_encoder.pkl", "rb") as f:
    season_encoder = pickle.load(f)

# ── Load training data for SHAP/LIME background ──────────────────────────────
_df = pd.read_csv("datasets/data1.csv")
_X  = _df.drop("label", axis=1)             # keep as DataFrame → named columns
_X_scaled = crop_scaler.transform(_X)
X_train_bg = shap.sample(_X_scaled, 100)     # 100-sample background for SHAP

FEATURE_NAMES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

# ── SHAP explainer (created once at startup — expensive) ────────────────────
shap_explainer = shap.Explainer(crop_model.predict_proba, X_train_bg)

# ── LIME explainer (created once at startup) ─────────────────────────────────
lime_explainer = lime.lime_tabular.LimeTabularExplainer(
    training_data=X_train_bg,
    feature_names=FEATURE_NAMES,
    class_names=list(crop_label_encoder.classes_),
    mode="classification"
)

# ── Crop name mapping (model 1 → model 2 naming) ────────────────────────────
crop_name_mapping = {
    'mungbean':    'moong(green gram)',
    'pigeonpeas':  'arhar/tur',
    'chickpea':    'gram',
    'lentil':      'masoor',
    'cotton':      'cotton(lint)',
    'pomegranate': 'pome granet',
    'kidneybeans': 'peas & beans (pulses)',
    'rice':        'paddy',
    'mothbeans':   'cowpea(lobia)'
}

# ── Helper: clean up old plot images ─────────────────────────────────────────
def cleanup_old_plots(folder="static/plots", keep=20):
    """Keep only the most recent `keep` files to avoid disk bloat."""
    files = sorted(
        [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".png")],
        key=os.path.getmtime
    )
    for f in files[:-keep]:
        os.remove(f)

# ── Generate SHAP waterfall plot ─────────────────────────────────────────────
def generate_shap_plot(input_scaled, predicted_class_idx):
    os.makedirs("static/plots", exist_ok=True)

    shap_vals = shap_explainer(input_scaled)   # shape: (1, 7, n_classes)

    explanation = shap.Explanation(
        values        = shap_vals[0, :, predicted_class_idx].values,
        base_values   = shap_vals[0, :, predicted_class_idx].base_values,
        feature_names = FEATURE_NAMES
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    shap.waterfall_plot(explanation, show=False)

    fname = f"plots/shap_{uuid.uuid4().hex[:8]}.png"
    plt.savefig(f"static/{fname}", bbox_inches="tight", dpi=120, facecolor="#f8f4ec")
    plt.close("all")
    cleanup_old_plots()
    return fname

# ── Generate LIME bar chart ──────────────────────────────────────────────────
def generate_lime_plot(input_scaled, predicted_class_idx):
    os.makedirs("static/plots", exist_ok=True)

    lime_exp = lime_explainer.explain_instance(
        data_row     = input_scaled[0],
        predict_fn   = crop_model.predict_proba,
        num_features = 7,
        top_labels   = 1
    )

    label_to_show = list(lime_exp.available_labels())[0]

    fig = lime_exp.as_pyplot_figure(label=label_to_show)
    fig.set_size_inches(8, 5)
    fig.patch.set_facecolor("#f8f4ec")
    plt.title(
        f"LIME — Feature Contributions\n"
        f"(Predicting: {crop_label_encoder.classes_[predicted_class_idx].title()})",
        fontsize=12, fontweight="bold", pad=10
    )
    plt.tight_layout()

    fname = f"plots/lime_{uuid.uuid4().hex[:8]}.png"
    plt.savefig(f"static/{fname}", bbox_inches="tight", dpi=120, facecolor="#f8f4ec")
    plt.close("all")
    cleanup_old_plots()
    return fname

# ── LLM callers ──────────────────────────────────────────────────────────────
def call_gemini(model, prompt):
    """Returns text, or raises an exception so the next model is tried."""
    response = requests.post(
        GEMINI_URL.format(model=model),
        headers={"Content-Type": "application/json",
                 "x-goog-api-key": GEMINI_API_KEY},
        json={
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.3, "maxOutputTokens": 5000}
        },
        timeout=30
    )
    if response.status_code != 200:
        raise RuntimeError(f"HTTP {response.status_code}: {response.text[:200]}")

    data = response.json()
    parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts).strip()
    if not text:
        raise RuntimeError("Empty response")
    return text


def call_groq(model, prompt):
    """Returns text, or raises an exception so the next model is tried."""
    response = requests.post(
        GROQ_URL,
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {GROQ_API_KEY}"},
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
            "max_tokens": 1024
        },
        timeout=30
    )
    if response.status_code != 200:
        raise RuntimeError(f"HTTP {response.status_code}: {response.text[:200]}")

    text = response.json()["choices"][0]["message"]["content"].strip()
    if not text:
        raise RuntimeError("Empty response")
    return text


def offline_description(crop, yield_val, state, season, area):
    """Last-resort answer when every AI model fails (no internet / quota over)."""
    return (
        f"🌾 Why {crop}?\n"
        f"Based on your soil nutrients (N, P, K, pH) and climate conditions, the ML model "
        f"found {crop} to be the best match among all the crops it was trained on.\n\n"
        f"📊 About your yield:\n"
        f"The predicted yield is {yield_val:.2f} tons/hectare, so about "
        f"{yield_val * area:.1f} tons in total for {area} hectares in {state} ({season} season).\n\n"
        f"💡 Tip:\n"
        f"Get a soil test before sowing and consult your local Krishi Vigyan Kendra "
        f"for {crop}-specific fertiliser and irrigation advice.\n\n"
        f"(AI explanation unavailable right now — showing standard summary.)"
    )

# ── Natural-language explanation with full fallback chain ────────────────────
def get_crop_description(crop, yield_val, N, P, K, temperature,
                         humidity, ph, rainfall, state, season, area):
    prompt = f"""You are a professional agricultural expert assistant for Indian farmers.

Given the following data:
- Soil: Nitrogen={N}, Phosphorus={P}, Potassium={K}, pH={ph}
- Climate: Temperature={temperature}°C, Humidity={humidity}%, Rainfall={rainfall}mm
- Location: {state}, Season={season}, Area={area} hectares
- AI Recommended Crop: {crop}
- Predicted Yield: {yield_val:.2f} tons/hectare (Total: {yield_val * area:.1f} tons)

Respond in exactly this format:

🌾 Why {crop}?
[2 sentences explaining why this crop suits the soil and climate conditions above]

📊 About your yield:
[1-2 sentences about what {yield_val:.2f} tons/hectare means for {state} in {season} season and total expected harvest]

💡 Tip:
[One specific, practical farming tip for {crop} in {season} season]

Be professional, specific and concise. Do not add any extra sections."""

    # 1) Try every Gemini model
    if GEMINI_API_KEY:
        for model in GEMINI_MODELS:
            try:
                text = call_gemini(model, prompt)
                print(f"[LLM] ✅ Gemini: {model}")
                return text
            except Exception as e:
                print(f"[LLM] ❌ Gemini {model} failed → {e}")
    else:
        print("[LLM] ⚠️ GEMINI_API_KEY not set — skipping Gemini")

    # 2) Then every Groq model
    if GROQ_API_KEY:
        for model in GROQ_MODELS:
            try:
                text = call_groq(model, prompt)
                print(f"[LLM] ✅ Groq: {model}")
                return text
            except Exception as e:
                print(f"[LLM] ❌ Groq {model} failed → {e}")
    else:
        print("[LLM] ⚠️ GROQ_API_KEY not set — skipping Groq")

    # 3) Offline fallback — the app never breaks
    print("[LLM] ⚠️ All models failed — using offline description")
    return offline_description(crop, yield_val, state, season, area)

# ── Routes ───────────────────────────────────────────────────────────────────
@app.route("/")
def home():
    return render_template("index.html",
                           states=list(state_encoder.classes_),
                           seasons=list(season_encoder.classes_),
                           crop_text="", yield_text="",
                           description="",
                           shap_img=None, lime_img=None)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        N           = float(request.form["N"])
        P           = float(request.form["P"])
        K           = float(request.form["K"])
        temperature = float(request.form["temperature"])
        humidity    = float(request.form["humidity"])
        ph          = float(request.form["ph"])
        rainfall    = float(request.form["rainfall"])
        state       = request.form["State"]
        season      = request.form["Season"]
        crop_year   = int(request.form["Crop_Year"])
        area        = float(request.form["Area"])

        # ── Step 1: Crop Prediction ──────────────────────────────────────────
        crop_features        = pd.DataFrame([[N, P, K, temperature, humidity, ph, rainfall]],
                                            columns=FEATURE_NAMES)
        crop_features_scaled = crop_scaler.transform(crop_features)
        pred_encoded         = crop_model.predict(crop_features_scaled)[0]
        predicted_crop       = crop_label_encoder.inverse_transform([pred_encoded])[0]

        # ── Step 2: SHAP plot ────────────────────────────────────────────────
        shap_img = generate_shap_plot(crop_features_scaled, pred_encoded)

        # ── Step 3: LIME plot ────────────────────────────────────────────────
        lime_img = generate_lime_plot(crop_features_scaled, pred_encoded)

        # ── Step 4: Crop name mapping (bridge between 2 datasets) ────────────
        predicted_crop_normalized = predicted_crop.strip().lower()
        mapped_crop = crop_name_mapping.get(predicted_crop_normalized,
                                            predicted_crop_normalized)

        encoder_classes_lower = [c.strip().lower() for c in crop_encoder.classes_]

        if mapped_crop not in encoder_classes_lower:
            matches = get_close_matches(mapped_crop, encoder_classes_lower, n=1, cutoff=0.5)
            if matches:
                mapped_crop = matches[0]
            else:
                return render_template("index.html",
                    states=list(state_encoder.classes_),
                    seasons=list(season_encoder.classes_),
                    crop_text=f"🌱 Recommended Crop: {predicted_crop.title()}",
                    yield_text="⚠️ Yield prediction not available for this crop",
                    description="", shap_img=shap_img, lime_img=lime_img)

        actual_crop = crop_encoder.classes_[encoder_classes_lower.index(mapped_crop)]

        # ── Step 5: Yield Prediction ─────────────────────────────────────────
        state_value      = state_encoder.transform([state])[0]
        crop_value       = crop_encoder.transform([actual_crop])[0]
        season_value     = season_encoder.transform([season])[0]
        yield_features   = np.array([[state_value, crop_value, season_value, crop_year, area]])
        yield_prediction = yield_model.predict(yield_features)[0]

        # ── Step 6: AI explanation (Gemini → Groq → offline) ────────────────
        description = get_crop_description(
            predicted_crop.title(), yield_prediction,
            N, P, K, temperature, humidity, ph, rainfall,
            state, season, area
        )

        return render_template("index.html",
            states=list(state_encoder.classes_),
            seasons=list(season_encoder.classes_),
            crop_text=f"🌱 Recommended Crop: {predicted_crop.title()}",
            yield_text=f"🌾 Predicted Yield: {yield_prediction:.2f} tons/hectare",
            description=description,
            shap_img=shap_img,
            lime_img=lime_img)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return render_template("index.html",
            states=list(state_encoder.classes_),
            seasons=list(season_encoder.classes_),
            crop_text="⚠️ Error occurred",
            yield_text=str(e),
            description="", shap_img=None, lime_img=None)

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)