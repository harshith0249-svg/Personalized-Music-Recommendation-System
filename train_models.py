
import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# -----------------------------------------
# STEP 1: LOAD DATASET
# -----------------------------------------

df = pd.read_csv("dataset/model_ready_tracks.csv")

print("DATASET LOADED")
print("Original Shape:", df.shape)

# -----------------------------------------
# STEP 2: SELECT FEATURES AND TARGET
# -----------------------------------------

features = [
    "danceability",
    "energy",
    "acousticness",
    "instrumentalness",
    "valence",
    "tempo",
    "loudness",
    "speechiness"
]

X = df[features]
y = df["track_genre"]

# -----------------------------------------
# STEP 3: CREATE A REPRESENTATIVE SAMPLE
# -----------------------------------------

# Use 20% of songs from each genre
# This makes KNN training faster while
# preserving genre representation.

sample_df = (
    df.groupby("track_genre", group_keys=False)
    .sample(frac=0.20, random_state=42)
)

X = sample_df[features]
y = sample_df["track_genre"]

print("\nSample Dataset Shape:", sample_df.shape)

# -----------------------------------------
# STEP 4: SPLIT TRAINING AND TESTING DATA
# -----------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", X_train.shape[0])
print("Testing Samples:", X_test.shape[0])

# -----------------------------------------
# STEP 5: CREATE ML MODELS
# -----------------------------------------

models = {
    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", KNeighborsClassifier(
            n_neighbors=5,
            weights="distance",
            algorithm="auto"
        ))
    ]),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=20,
        min_samples_leaf=2,
        random_state=42
    )
}

results = []

os.makedirs("models", exist_ok=True)
os.makedirs("static/graphs", exist_ok=True)

# -----------------------------------------
# STEP 6: TRAIN AND EVALUATE MODELS
# -----------------------------------------

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test, predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test, predictions,
        average="weighted",
        zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    print("\n", name, "Results")
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)

    # Save trained model
    filename = f"models/{name.lower().replace(' ', '_')}_model.pkl"

    joblib.dump(model, filename)

    print("Model saved:", filename)

    # Save classification report
    report = classification_report(
        y_test,
        predictions,
        zero_division=0
    )

    with open(
        f"models/{name.lower().replace(' ', '_')}_report.txt",
        "w"
    ) as file:
        file.write(report)

    # Save confusion matrix
    labels = sorted(y.unique())

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    plt.figure(figsize=(16, 13))

    sns.heatmap(
        cm,
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels
    )

    plt.title(f"{name} Confusion Matrix")
    plt.xlabel("Predicted Genre")
    plt.ylabel("Actual Genre")
    plt.xticks(rotation=90, fontsize=5)
    plt.yticks(fontsize=5)
    plt.tight_layout()

    plt.savefig(
        f"static/graphs/{name.lower().replace(' ', '_')}_confusion_matrix.png"
    )

    plt.close()

# -----------------------------------------
# STEP 7: COMPARE MODEL PERFORMANCE
# -----------------------------------------

results_df = pd.DataFrame(results)

print("\n================================")
print("FINAL MODEL COMPARISON")
print("================================")

print(results_df.to_string(index=False))

results_df.to_csv(
    "models/model_comparison.csv",
    index=False
)

# -----------------------------------------
# STEP 8: VISUALIZE MODEL COMPARISON
# -----------------------------------------

comparison = results_df.set_index("Model")

comparison.plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("KNN vs Decision Tree Performance")
plt.ylabel("Performance Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig(
    "static/graphs/model_comparison.png"
)

plt.show()

print("\nMACHINE LEARNING TRAINING COMPLETED!")
print("Models and evaluation results saved successfully.")
