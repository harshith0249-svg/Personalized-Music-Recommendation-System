
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_tracks.csv")

# Create folder for graphs
os.makedirs("static/graphs", exist_ok=True)

print("EXPLORATORY DATA ANALYSIS")
print("=" * 45)

# 1. Dataset information
print("\nDataset Shape:", df.shape)
print("\nDataset Information:")
print(df.info())

# 2. Top 10 music genres
plt.figure(figsize=(12, 6))

top_genres = df["track_genre"].value_counts().head(10)

sns.barplot(x=top_genres.values, y=top_genres.index)

plt.title("Top 10 Music Genres")
plt.xlabel("Number of Songs")
plt.ylabel("Genre")
plt.tight_layout()

plt.savefig("static/graphs/top_genres.png")
plt.show()

# 3. Popularity distribution
plt.figure(figsize=(10, 5))

sns.histplot(df["popularity"], bins=30, kde=True)

plt.title("Music Popularity Distribution")
plt.xlabel("Popularity")
plt.ylabel("Number of Songs")
plt.tight_layout()

plt.savefig("static/graphs/popularity.png")
plt.show()

# 4. Audio feature distributions
audio_features = [
    "danceability",
    "energy",
    "acousticness",
    "instrumentalness",
    "valence",
    "tempo"
]

df[audio_features].hist(
    figsize=(12, 8),
    bins=30
)

plt.suptitle("Distribution of Music Audio Features")
plt.tight_layout()

plt.savefig("static/graphs/audio_features.png")
plt.show()

# 5. Correlation heatmap
plt.figure(figsize=(10, 8))

correlation = df[audio_features].corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Between Audio Features")
plt.tight_layout()

plt.savefig("static/graphs/correlation_heatmap.png")
plt.show()

# 6. Average popularity by genre
genre_popularity = (
    df.groupby("track_genre")["popularity"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(12, 6))

sns.barplot(
    x=genre_popularity.values,
    y=genre_popularity.index
)

plt.title("Top 10 Genres by Average Popularity")
plt.xlabel("Average Popularity")
plt.ylabel("Genre")
plt.tight_layout()

plt.savefig("static/graphs/genre_popularity.png")
plt.show()

print("\nEDA COMPLETED SUCCESSFULLY!")
print("All graphs saved in static/graphs/")
