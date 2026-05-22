from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


DATASET_PATH = Path(
    r"C:\Users\chash\OneDrive\Desktop\Song Genre Prediction\Data\features_3_sec.csv"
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

    candidates = {
        "Random Forest": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=500,
                        random_state=42,
                        class_weight="balanced",
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Extra Trees": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    ExtraTreesClassifier(
                        n_estimators=600,
                        random_state=42,
                        class_weight="balanced",
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "SVM RBF": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", SVC(C=10, gamma="scale", probability=True, random_state=42)),
            ]
        ),
        "KNN": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", KNeighborsClassifier(n_neighbors=5, weights="distance")),
            ]
        ),
    }

    results = []
    best_name = None
    best_model = None
    best_predictions = None
    best_accuracy = -1

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        results.append((name, accuracy))
        print(f"{name}: {accuracy:.4f}")

        if accuracy > best_accuracy:
            best_name = name
            best_model = model
            best_predictions = predictions
            best_accuracy = accuracy

    labels = sorted(y.unique())
    matrix = confusion_matrix(y_test, best_predictions, labels=labels)
    report = classification_report(y_test, best_predictions, output_dict=True)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(best_model, MODEL_DIR / "song_genre_model.joblib")
    joblib.dump(list(X.columns), MODEL_DIR / "feature_columns.joblib")
    joblib.dump(X.mean().to_dict(), MODEL_DIR / "feature_defaults.joblib")
    joblib.dump(
        {
            "accuracy": best_accuracy,
            "algorithm": best_name,
            "labels": labels,
            "classification_report": report,
            "confusion_matrix": matrix.tolist(),
            "dataset_rows": len(df),
            "feature_count": len(X.columns),
            "test_size": len(X_test),
            "candidate_results": results,
        },
        MODEL_DIR / "metrics.joblib",
    )

    with (MODEL_DIR / "training_report.txt").open("w", encoding="utf-8") as file:
        file.write("Song Genre Prediction - Best Model Training Report\n")
        file.write("=================================================\n\n")
        file.write(f"Dataset: {DATASET_PATH}\n")
        file.write(f"Rows: {len(df)}\n")
        file.write(f"Features: {len(X.columns)}\n")
        file.write(f"Best algorithm: {best_name}\n")
        file.write(f"Best accuracy: {best_accuracy:.4f}\n\n")
        file.write("Candidate Results:\n")
        for name, accuracy in results:
            file.write(f"- {name}: {accuracy:.4f}\n")
        file.write("\nClassification Report:\n")
        file.write(classification_report(y_test, best_predictions))
        file.write("\nConfusion Matrix Labels:\n")
        file.write(", ".join(labels))
        file.write("\n\nConfusion Matrix:\n")
        file.write(str(matrix))

    print(f"\nBest model: {best_name}")
    print(f"Best accuracy: {best_accuracy:.4f}")
    print(f"Saved model files in: {MODEL_DIR.resolve()}")


if __name__ == "__main__":
    main()
