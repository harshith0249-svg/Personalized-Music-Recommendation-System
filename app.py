
from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import joblib

app = Flask(__name__)

# Load combined recommendation data
saved_data = joblib.load("models/mood_recommender.pkl")

df = saved_data["tracks"].reset_index(drop=True)
scaler = saved_data["scaler"]
features = saved_data["features"]

# Mood profiles in the same feature order used during training
moods = {
    "Happy": {
        "emoji": "😊",
        "description": "Feel-good songs to lift your mood",
        "features": [0.80, 0.80, 0.15, 0.05, 0.85, 125, -5, 0.08]
    },
    "Sad": {
        "emoji": "🥺",
        "description": "Soft and emotional songs",
        "features": [0.45, 0.30, 0.60, 0.10, 0.20, 85, -10, 0.05]
    },
    "Relaxed": {
        "emoji": "😌",
        "description": "Calm music to help you unwind",
        "features": [0.45, 0.20, 0.75, 0.25, 0.55, 85, -12, 0.04]
    },
    "Energetic": {
        "emoji": "⚡",
        "description": "High-energy music to get you moving",
        "features": [0.65, 0.95, 0.05, 0.10, 0.65, 140, -4, 0.08]
    },
    "Romantic": {
        "emoji": "❤️",
        "description": "Melodic songs for romantic moments",
        "features": [0.55, 0.45, 0.40, 0.05, 0.65, 95, -8, 0.04]
    },
    "Focused": {
        "emoji": "🎧",
        "description": "Music for concentration",
        "features": [0.35, 0.35, 0.50, 0.65, 0.35, 100, -10, 0.03]
    }
}

# Available language choices
languages = [
    "All Languages",
    "English",
    "Kannada",
    "Hindi",
    "Telugu",
    "Tamil",
    "Malayalam"
]


def recommend_songs(mood, language, number_of_songs=20):

    # Filter by verified language
    if language == "All Languages":
        filtered_df = df.copy()
    else:
        filtered_df = df[
            df["language"].str.lower() == language.lower()
        ].copy()

    if filtered_df.empty:
        return []

    # Get selected mood's audio profile
    target = pd.DataFrame(
        [moods[mood]["features"]],
        columns=features
    )

    # Scale mood profile
    scaled_target = scaler.transform(target)

    # Scale selected songs using the same scaler
    song_features = scaler.transform(
        filtered_df[features]
    )

    # Calculate similarity distances
    distances = np.linalg.norm(
        song_features - scaled_target,
        axis=1
    )

    filtered_df["distance"] = distances

    # Closest songs first
    filtered_df = filtered_df.sort_values(
        by="distance",
        ascending=True
    )

    # Remove duplicate songs
    filtered_df = filtered_df.drop_duplicates(
        subset=["track_name", "artists"]
    )

    results = []

    for _, song in filtered_df.head(number_of_songs).iterrows():

        results.append({
            "track_name": song["track_name"],
            "artists": song["artists"],
            "track_genre": song["track_genre"],
            "language": song["language"]
        })

    return results


@app.route("/", methods=["GET", "POST"])
def home():

    selected_mood = None
    selected_language = None
    recommendations = []
    message = ""

    if request.method == "POST":

        selected_mood = request.form.get("mood")
        selected_language = request.form.get("language")

        if selected_mood not in moods:
            message = "Please select a valid mood."

        elif selected_language not in languages:
            message = "Please select a valid language."

        else:
            recommendations = recommend_songs(
                selected_mood,
                selected_language
            )

            if not recommendations:
                message = "No matching songs found."

            elif len(recommendations) < 20:
                message = (
                    f"Only {len(recommendations)} verified songs "
                    "are currently available for this language."
                )

    return render_template(
        "index.html",
        moods=moods,
        languages=languages,
        selected_mood=selected_mood,
        selected_language=selected_language,
        recommendations=recommendations,
        message=message
    )


if __name__ == "__main__":
    app.run(debug=True)
