# Song Genre Prediction Project

A fresh machine learning and Flask website project using the GTZAN music genre dataset.

## Dataset

This project uses:

```text
C:\Users\chash\OneDrive\Desktop\Song Genre Prediction\Data\features_30_sec.csv
```

The dataset has 1000 songs and 10 genres:

```text
blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock
```

## Train the model

```powershell
python train_model.py
```

This creates:

```text
model/song_genre_model.joblib
model/feature_columns.joblib
model/feature_defaults.joblib
model/metrics.joblib
model/training_report.txt
```

## How to run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Then open:

```text
http://127.0.0.1:5000
```

The website reads the saved model automatically after training.

## Deploy on Render

1. Upload this project to a GitHub repository.
2. Create a new Render Web Service from that repository.
3. Use this start command:

```text
python app.py
```

The app reads Render's `PORT` environment variable automatically.
