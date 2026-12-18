
import pandas as pd

# Load the language dataset
df = pd.read_csv(
    "dataset/language_tracks.csv",
    encoding="cp1252"
)

# Standardize column names
df = df.rename(columns={
    "Track Name": "track_name",
    "Artist Name(s)": "artists",
    "Language": "language",
    "Mood": "mood",
    "Danceability": "danceability",
    "Energy": "energy",
    "Acousticness": "acousticness",
    "Instrumentalness": "instrumentalness",
    "Valence": "valence",
    "Tempo": "tempo",
    "Loudness": "loudness",
    "Speechiness": "speechiness",
    "Liveness": "liveness",
    "Genre_category": "track_genre"
})

# Keep the required columns
required_columns = [
    "track_name",
    "artists",
    "language",
    "mood",
    "track_genre",
    "danceability",
    "energy",
    "acousticness",
    "instrumentalness",
    "valence",
    "tempo",
    "loudness",
    "speechiness"
]

df = df[required_columns].copy()

# Clean text values
for column in ["track_name", "artists", "language", "mood"]:
    df[column] = df[column].astype("string").str.strip()

# Clean numerical values
numeric_columns = [
    "danceability",
    "energy",
    "acousticness",
    "instrumentalness",
    "valence",
    "tempo",
    "loudness",
    "speechiness"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# Remove incomplete records
df = df.dropna(subset=required_columns)

# Remove duplicate songs
df = df.drop_duplicates(
    subset=["track_name", "artists", "language"]
)

# Save prepared dataset
output_path = "dataset/language_tracks_cleaned.csv"
df.to_csv(output_path, index=False)

print("\nLANGUAGE DATA PREPARATION COMPLETED!")
print("Total songs:", len(df))

print("\nLanguage distribution:")
print(df["language"].value_counts())

print("\nMood distribution:")
print(df["mood"].value_counts())

print("\nSaved to:", output_path)
