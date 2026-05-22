import os
import tempfile
import warnings
from pathlib import Path

import joblib
import librosa
import numpy as np
import pandas as pd
from flask import Flask, render_template_string, request


warnings.filterwarnings("ignore", category=FutureWarning, module="librosa")

ROOT = Path(__file__).resolve().parent
MODEL_PATHS = [
    ROOT / "model" / "song_genre_model.joblib",
    ROOT / "song_genre_model.joblib",
]
METRICS_PATHS = [
    ROOT / "model" / "metrics.joblib",
    ROOT / "metrics.joblib",
]

FEATURE_COLUMNS = [
    "length",
    "chroma_stft_mean",
    "chroma_stft_var",
    "rms_mean",
    "rms_var",
    "spectral_centroid_mean",
    "spectral_centroid_var",
    "spectral_bandwidth_mean",
    "spectral_bandwidth_var",
    "rolloff_mean",
    "rolloff_var",
    "zero_crossing_rate_mean",
    "zero_crossing_rate_var",
    "harmony_mean",
    "harmony_var",
    "perceptr_mean",
    "perceptr_var",
    "tempo",
    *[item for index in range(1, 21) for item in (f"mfcc{index}_mean", f"mfcc{index}_var")],
]

PAGE = """<!doctype html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Song Genre Predictor</title>
    <link rel="stylesheet" href="/static/styles.css">
</head>
<body>
    <main class="app-shell">
        <section class="hero">
            <div>
                <p class="eyebrow">Machine Learning Demo</p>
                <h1>Song Genre Predictor</h1>
                <p class="intro">Upload an MP3 or WAV file and the model will predict its genre.</p>
            </div>
            <div class="status-card">
                <span class="status-dot {{ 'ready' if model_loaded else 'demo' }}"></span>
                <div>
                    <strong>{{ 'Model connected' if model_loaded else 'Model missing' }}</strong>
                    <p>{{ 'Using Python audio feature extraction with the trained GTZAN classifier.' if model_loaded else 'The saved model file was not found.' }}</p>
                </div>
            </div>
        </section>

        <section class="workspace">
            <form method="post" enctype="multipart/form-data" class="predictor-panel">
                <div class="panel-heading">
                    <h2>Upload Song</h2>
                    <button type="submit">Predict Genre</button>
                </div>
                <div class="upload-zone">
                    <input name="song" type="file" accept="audio/*" required>
                    <div>
                        <strong>Choose an MP3 or WAV file</strong>
                        <p>The website extracts audio features from your song and sends them to the trained model.</p>
                    </div>
                </div>
            </form>

            <aside class="result-panel">
                {% if result %}
                <p class="eyebrow">Prediction</p>
                <h2>{{ result.genre }}</h2>
                {% if result.confidence %}
                <div class="confidence"><span style="width: {{ result.confidence }}%"></span></div>
                <p class="confidence-label">{{ result.confidence }}% confidence</p>
                {% endif %}
                <p class="note">{{ result.message }}</p>
                {% else %}
                <p class="eyebrow">Result</p>
                <h2>Ready to predict</h2>
                <p class="note">Upload a song and click Predict Genre.</p>
                {% endif %}
            </aside>
        </section>

        <section class="project-info">
            <div>
                <h2>About The Project</h2>
                <p>This local web app accepts an uploaded song, extracts numerical audio features, and predicts a genre using the best trained GTZAN model.</p>
            </div>
            <div class="metrics">
                <div><strong>Dataset</strong><span>{{ metrics.dataset_rows or 1000 }} songs</span></div>
                <div><strong>Accuracy</strong><span>{% if metrics.accuracy %}{{ "%.2f"|format(metrics.accuracy * 100) }}%{% else %}Trained model{% endif %}</span></div>
                <div><strong>Model</strong><span>{{ metrics.algorithm or 'Classifier' }}</span></div>
            </div>
        </section>
    </main>
</body>
</html>"""

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024


def load_first(paths):
    for path in paths:
        if path.exists():
            return joblib.load(path)
    return None


MODEL = load_first(MODEL_PATHS)
METRICS = load_first(METRICS_PATHS) or {}


def stat_pair(values):
    return float(np.mean(values)), float(np.var(values))


def extract_segment_features(y, sr):
    harmony, perceptr = librosa.effects.hpss(y)
    tempo = librosa.beat.tempo(y=y, sr=sr)
    tempo_value = float(np.ravel(tempo)[0]) if len(np.ravel(tempo)) else 120.0

    values = {"length": int(len(y))}
    feature_arrays = {
        "chroma_stft": librosa.feature.chroma_stft(y=y, sr=sr),
        "rms": librosa.feature.rms(y=y),
        "spectral_centroid": librosa.feature.spectral_centroid(y=y, sr=sr),
        "spectral_bandwidth": librosa.feature.spectral_bandwidth(y=y, sr=sr),
        "rolloff": librosa.feature.spectral_rolloff(y=y, sr=sr),
        "zero_crossing_rate": librosa.feature.zero_crossing_rate(y),
        "harmony": harmony,
        "perceptr": perceptr,
    }

    for name, array in feature_arrays.items():
        mean, var = stat_pair(array)
        values[f"{name}_mean"] = mean
        values[f"{name}_var"] = var

    values["tempo"] = tempo_value

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    for index, row in enumerate(mfcc, start=1):
        mean, var = stat_pair(row)
        values[f"mfcc{index}_mean"] = mean
        values[f"mfcc{index}_var"] = var

    return pd.DataFrame([[values[column] for column in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)


def extract_features(path):
    y, sr = librosa.load(path, mono=True, duration=90)
    if len(y) == 0:
        raise ValueError("The uploaded audio file could not be read.")

    segment_length = sr * 3
    rows = []
    for start in range(0, len(y) - segment_length + 1, segment_length):
        segment = y[start:start + segment_length]
        if float(np.sqrt(np.mean(segment ** 2))) < 0.005:
            continue
        rows.append(extract_segment_features(segment, sr))

    if not rows:
        rows.append(extract_segment_features(y[:segment_length], sr))

    return pd.concat(rows, ignore_index=True)


def predict_song(rows):
    if hasattr(MODEL, "predict_proba"):
        probabilities = MODEL.predict_proba(rows)
        average = np.mean(probabilities, axis=0)
        best_index = int(np.argmax(average))
        genre = str(MODEL.classes_[best_index]).title()
        confidence = round(float(average[best_index]) * 100, 2)
        top = sorted(
            [
                (str(label).title(), round(float(score) * 100, 2))
                for label, score in zip(MODEL.classes_, average)
            ],
            key=lambda item: item[1],
            reverse=True,
        )[:3]
        return genre, confidence, top

    predictions = MODEL.predict(rows)
    labels, counts = np.unique(predictions, return_counts=True)
    best_index = int(np.argmax(counts))
    genre = str(labels[best_index]).title()
    confidence = round(float(counts[best_index] / len(predictions)) * 100, 2)
    top = sorted(
        [(str(label).title(), round(float(count / len(predictions)) * 100, 2)) for label, count in zip(labels, counts)],
        key=lambda item: item[1],
        reverse=True,
    )[:3]
    return genre, confidence, top


@app.route("/static/styles.css")
def styles():
    style_path = ROOT / "static" / "styles.css"
    if not style_path.exists():
        style_path = ROOT / "styles.css"
    return style_path.read_text(encoding="utf-8"), 200, {"Content-Type": "text/css"}


@app.route("/", methods=["GET", "POST"])
def index():
    result = None

    if request.method == "POST":
        if MODEL is None:
            result = {"genre": "Model missing", "confidence": None, "message": "The saved model file was not found."}
        else:
            uploaded = request.files.get("song")
            if not uploaded or uploaded.filename == "":
                result = {"genre": "No file selected", "confidence": None, "message": "Please choose an MP3 or WAV file."}
            else:
                suffix = Path(uploaded.filename).suffix or ".mp3"
                temp_path = None
                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
                        uploaded.save(temp.name)
                        temp_path = temp.name

                    rows = extract_features(temp_path)
                    genre, confidence, top = predict_song(rows)
                    top_text = ", ".join(f"{label} {score}%" for label, score in top)
                    if confidence < 45:
                        message = f"Low confidence. Closest GTZAN matches: {top_text}. This dataset has only 10 broad Western genres."
                    else:
                        message = f"Combined prediction from {len(rows)} three-second song segments. Top matches: {top_text}."
                    result = {
                        "genre": genre,
                        "confidence": confidence,
                        "message": message,
                    }
                except Exception as error:
                    result = {"genre": "Could not process file", "confidence": None, "message": str(error)}
                finally:
                    if temp_path:
                        Path(temp_path).unlink(missing_ok=True)

    return render_template_string(PAGE, result=result, metrics=METRICS, model_loaded=MODEL is not None)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5001"))
    host = "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1"
    app.run(host=host, port=port)
