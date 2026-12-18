
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# Load both datasets
original_df = pd.read_csv("dataset/model_ready_tracks.csv")
language_df = pd.read_csv("dataset/language_tracks_cleaned.csv")

# Audio features used for mood matching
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

# Prepare original Spotify songs
original_df = original_df.copy()
original_df["language"] = "Unknown"
original_df["mood"] = "Unknown"

# Keep the common columns
original_columns = [
    "track_name", "artists", "track_genre",
    "language", "mood"
] + features

original_df = original_df[original_columns]

# Prepare additional language-labelled songs
language_df = language_df[original_columns]

# Combine both datasets
combined_df = pd.concat(
    [original_df, language_df],
    ignore_index=True
)

# Clean numeric features
for column in features:
    combined_df[column] = pd.to_numeric(
        combined_df[column], errors="coerce"
    )

combined_df = combined_df.replace(
    [np.inf, -np.inf], np.nan
)

combined_df = combined_df.dropna(
    subset=features + ["track_name", "artists", "language"]
)

# Remove duplicate songs
combined_df = combined_df.drop_duplicates(
    subset=["track_name", "artists", "language"]
).reset_index(drop=True)

# Scale audio features
scaler = StandardScaler()

scaled_features = scaler.fit_transform(
    combined_df[features]
)

# Save combined recommendation data
combined_df.to_csv(
    "dataset/combined_tracks.csv",
    index=False
)

# Save scaler and data for Flask
import joblib

saved_data = {
    "tracks": combined_df,
    "features": features,
    "scaler": scaler,
    "scaled_features": scaled_features
}

joblib.dump(
    saved_data,
    "models/mood_recommender.pkl"
)

print("\n================================")
print("COMBINED RECOMMENDATION DATA READY")
print("================================")

print("Total songs:", len(combined_df))

print("\nLanguage distribution:")
print(combined_df["language"].value_counts())

print("\nMood distribution:")
print(combined_df["mood"].value_counts())

print("\nSaved combined dataset:")
print("dataset/combined_tracks.csv")

print("\nSaved recommendation model:")
print("models/mood_recommender.pkl")
