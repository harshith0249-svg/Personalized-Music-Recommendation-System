
import pandas as pd
import os

file_path = "dataset/spotify_tracks.csv"

if not os.path.exists(file_path):
    print("Dataset not found! Check the file location.")
else:
    df = pd.read_csv(file_path)

    print("\nDATASET LOADED SUCCESSFULLY!")
    print("-" * 40)

    print("Total Rows:", df.shape[0])
    print("Total Columns:", df.shape[1])

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nFirst 5 Songs:")
    print(df[['track_name', 'artists', 'track_genre']].head())

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDuplicate Rows:", df.duplicated().sum())

    print("\nNumber of Genres:", df['track_genre'].nunique())

    print("\nDataset Verification Completed!")
