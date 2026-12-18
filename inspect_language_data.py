
import pandas as pd

file_path = "dataset/language_tracks.csv"

try:
    df = pd.read_csv(file_path, encoding="cp1252")

    print("\n========== LANGUAGE DATASET CHECK ==========")

    print("\nDataset shape:")
    print(df.shape)

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nLanguage distribution:")
    print(df["Language"].value_counts().to_string())

    print("\nMood distribution:")
    print(df["Mood"].value_counts().to_string())

    print("\nSample songs:")
    print(
        df[["Track Name", "Artist Name(s)", "Language", "Mood"]]
        .head(10)
        .to_string(index=False)
    )

    print("\n========== CHECK COMPLETED ==========")

except Exception as e:
    print("Error:", e)
