from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATASET_PATH = Path(
    r"C:\Users\chash\OneDrive\Desktop\Song Genre Prediction\Data\features_30_sec.csv"
)
MODEL_DIR = Path("model")


def main():
    df = pd.read_csv(DATASET_PATH)

    X = df.drop(columns=["filename", "label"])
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    report = classification_report(y_test, predictions, output_dict=True)
    labels = sorted(y.unique())
    matrix = confusion_matrix(y_test, predictions, labels=labels)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "song_genre_model.joblib")
    joblib.dump(list(X.columns), MODEL_DIR / "feature_columns.joblib")
    joblib.dump(X.mean().to_dict(), MODEL_DIR / "feature_defaults.joblib")
    joblib.dump(
        {
            "accuracy": accuracy,
            "labels": labels,
            "classification_report": report,
            "confusion_matrix": matrix.tolist(),
            "dataset_rows": len(df),
            "feature_count": len(X.columns),
            "test_size": len(X_test),
        },
        MODEL_DIR / "metrics.joblib",
    )

    with (MODEL_DIR / "training_report.txt").open("w", encoding="utf-8") as file:
        file.write("Song Genre Prediction - Training Report\n")
        file.write("======================================\n\n")
        file.write(f"Dataset: {DATASET_PATH}\n")
        file.write(f"Rows: {len(df)}\n")
        file.write(f"Features: {len(X.columns)}\n")
        file.write(f"Test samples: {len(X_test)}\n")
        file.write(f"Accuracy: {accuracy:.4f}\n\n")
        file.write("Classification Report:\n")
        file.write(classification_report(y_test, predictions))
        file.write("\nConfusion Matrix Labels:\n")
        file.write(", ".join(labels))
        file.write("\n\nConfusion Matrix:\n")
        file.write(str(matrix))

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Saved model files in: {MODEL_DIR.resolve()}")


if __name__ == "__main__":
    main()
