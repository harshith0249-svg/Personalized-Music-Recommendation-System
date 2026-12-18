# 🎵 Personalized Music Recommendation System

## 📌 Project Overview

The Personalized Music Recommendation System is a Machine Learning-based web application that recommends songs according to the user's mood and preferred language.

The main aim of this project is to provide personalized music suggestions and improve the user's music discovery experience.

## 🎯 Objectives

- To recommend songs based on the user's mood.
- To provide song recommendations based on language preferences.
- To apply Machine Learning techniques in music recommendation.
- To develop a simple and user-friendly web application.

## ✨ Features

- Mood-based music recommendations.
- Language-based song filtering.
- Supports Hindi, Kannada, Telugu, Tamil, Malayalam and English selections.
- Interactive web interface.
- Data visualization using graphs.
- Machine Learning model implementation.

## 🧠 Machine Learning Algorithms

The project uses:

1. **K-Nearest Neighbors (KNN):** Used for music genre classification.
2. **Decision Tree:** Used for music genre classification.
3. **Mood Recommendation Model:** Recommends songs based on audio features and the selected mood.

## 🛠️ Technologies Used

- Python
- Flask
- HTML
- CSS
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

## 📂 Project Structure

```text
Personalized_Music_Recommendation_System/
│
├── app.py
├── dataset/
├── models/
├── static/
│   ├── style.css
│   └── graphs/
├── templates/
│   └── index.html
├── preprocessing.py
├── feature_engineering.py
├── train_models.py
├── recommendation_engine.py
├── mood_recommendation.py
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Execution

### Step 1: Clone the repository

```bash
git clone https://github.com/harshith0249-svg/Personalized-Music-Recommendation-System.git
```

### Step 2: Open the project folder

```bash
cd Personalized-Music-Recommendation-System
```

### Step 3: Create a virtual environment

```bash
python3 -m venv .venv
```

### Step 4: Activate the virtual environment

```bash
source .venv/bin/activate
```

### Step 5: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the application

```bash
python app.py
```

### Step 7: Open in browser

Visit:

http://127.0.0.1:5000

## 📊 Expected Output

The application allows users to select their mood and preferred language. Based on these selections, the system displays suitable song recommendations.

## 🚀 Future Enhancements

- Integration with Spotify API.
- More language-based song datasets.
- Improved recommendation accuracy.
- User login and personalized playlists.
- Real-time music recommendations.

## 👨‍💻 Project Type

Machine Learning | Flask Web Application

## 📌 Conclusion

The Personalized Music Recommendation System demonstrates how Machine Learning can be used to provide personalized music suggestions based on user preferences. It combines mood-based recommendations, language filtering and machine learning techniques in a simple web application.