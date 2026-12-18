
import pandas as pd
import os

# STEP 1: Load dataset
file_path = "dataset/spotify_tracks.csv"

df = pd.read_csv(file_path)

print("Original Dataset Shape:", df.shape)

# STEP 2: Remove unnecessary columns
if "Unnamed: 0" in df.columns:
    df.drop(columns=["Unnamed: 0"], inplace=True)

print("\nUnnecessary columns removed.")

# STEP 3: Check missing values
print("\nMissing values before cleaning:")
print(df.isnull().sum())

# STEP 4: Handle missing values
# Song name and artist are essential for recommendations
df.dropna(subset=["track_name", "artists"], inplace=True)

# Album name is not essential
df["album_name"] = df["album_name"].fillna("Unknown")

# STEP 5: Remove duplicate records
df.drop_duplicates(inplace=True)

# STEP 6: Check numerical data
numeric_columns = df.select_dtypes(include=["number"]).columns

print("\nNumerical column statistics:")
print(df[numeric_columns].describe())

# STEP 7: Check missing values after cleaning
print("\nMissing values after cleaning:")
print(df.isnull().sum())

# STEP 8: Save cleaned dataset
output_path = "dataset/cleaned_tracks.csv"

df.to_csv(output_path, index=False)

print("\n" + "=" * 45)
print("DATA PREPROCESSING COMPLETED!")
print("=" * 45)

print("Cleaned Dataset Shape:", df.shape)
print("Cleaned dataset saved at:", output_path)
