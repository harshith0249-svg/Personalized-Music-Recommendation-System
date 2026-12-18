
import pandas as pd
import joblib
import os

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

# Load the processed dataset
df = pd.read_csv("dataset/model_ready_tracks.csv")

# Audio features used to find similar songs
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

print("Preparing music recommendation system...")

# Scale the audio features
scaler = StandardScaler()
scaled_features = scaler.fit_transform(df[features])

# Train the similarity-based recommendation model
model = NearestNeighbors(
    n_neighbors=20,
    metric="euclidean",
    algorithm="auto"
)

model.fit(scaled_features)

# Save the recommendation model
os.makedirs("models", exist_ok=True)

joblib.dump(
    {
        "scaler": scaler,
        "model": model,
        "tracks": df,
        "features": features
    },
    "models/recommender.pkl"
)

print("\nRecommendation model trained successfully!")

# Ask the user for a song
song_query = input("\nEnter a song name: ").strip()

# Find matching songs
matches = df[
    df["track_name"].str.contains(
        song_query,
        case=False,
        na=False
    )
].head(10)

if matches.empty:
    print("Sorry! No matching song found.")

else:
    print("\nMatching songs:")

    for number, (_, song) in enumerate(matches.iterrows(), start=1):
        print(f"{number}. {song['track_name']} - {song['artists']}")

    choice = int(input("\nSelect a song number: "))

    if choice < 1 or choice > len(matches):
        print("Invalid selection.")

    else:
        selected_index = int(matches.index[choice - 1])
        selected_song = df.iloc[selected_index]

        # Find similar songs
        distances, indices = model.kneighbors(
            scaled_features[selected_index].reshape(1, -1)
        )

        print("\nRecommended Songs")
        print("=" * 45)

        count = 0

        for index in indices[0]:
            recommended_song = df.iloc[index]

            # Avoid recommending the same song again
            if (
                recommended_song["track_name"] == selected_song["track_name"]
                and recommended_song["artists"] == selected_song["artists"]
            ):
                continue

            print(
                f"{count + 1}. {recommended_song['track_name']} "
                f"- {recommended_song['artists']}"
            )

            count += 1

            if count == 5:
                break

        print("\nRecommendations generated successfully!")
