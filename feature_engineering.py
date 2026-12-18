
import pandas as pd

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_tracks.csv")

print("FEATURE ENGINEERING STARTED")
print("=" * 45)

# Select useful audio features
audio_features = [
    "danceability",
    "energy",
    "acousticness",
    "instrumentalness",
    "valence",
    "tempo",
    "loudness",
    "speechiness"
]

# Keep song information and selected features
selected_columns = [
    "track_name",
    "artists",
    "track_genre"
] + audio_features

df = df[selected_columns].copy()

# Convert audio features into numeric format
for column in audio_features:
    df[column] = pd.to_numeric(
        df[column], errors="coerce"
    )

# Remove records with missing or invalid feature values
df = df.dropna(subset=audio_features + ["track_genre"])

# Remove infinite values if present
import numpy as np

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=audio_features)

# Save the model-ready dataset
df.to_csv("dataset/model_ready_tracks.csv", index=False)

print("\nSelected Features:")
print(audio_features)

print("\nFinal Dataset Shape:", df.shape)

print("\nRemaining Missing Values:")
print(df.isnull().sum())

print("\nFeature Engineering Completed!")
print("Saved: dataset/model_ready_tracks.csv")
