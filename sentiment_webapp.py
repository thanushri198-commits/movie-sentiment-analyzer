# ==========================================
# Movie Review Sentiment Analyzer Web App
# ==========================================

import streamlit as st
import pandas as pd
import string
import nltk

from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Download stopwords (first time only)
nltk.download('stopwords')

# ==========================================
# Streamlit Page Config
# ==========================================

st.set_page_config(page_title="Movie Review Sentiment Analyzer")

st.title("🎬 Movie Review Sentiment Analyzer")
st.write("Enter a movie review below and click Predict!")

# ==========================================
# Load Dataset
# ==========================================

@st.cache_data
def load_data():
    data = pd.read_csv("movie_reviews.csv")
    return data

data = load_data()

# ==========================================
# Text Cleaning Function
# ==========================================

stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

data['cleaned_review'] = data['review'].apply(clean_text)

# ==========================================
# Train Model
# ==========================================

@st.cache_resource
def train_model():

    X = data['cleaned_review']
    y = data['sentiment']

    vectorizer = TfidfVectorizer()
    X_tfidf = vectorizer.fit_transform(X)

    model = LogisticRegression()
    model.fit(X_tfidf, y)

    return vectorizer, model

vectorizer, model = train_model()

# ==========================================
# User Input Section
# ==========================================

user_input = st.text_area("✍️ Enter your movie review:")

if st.button("Predict"):

    if user_input.strip() == "":
        st.warning("Please enter a review!")
    else:
        cleaned_input = clean_text(user_input)
        input_tfidf = vectorizer.transform([cleaned_input])

        prediction = model.predict(input_tfidf)[0]
        confidence = model.predict_proba(input_tfidf).max()

        # ==========================================
        # Display Result
        # ==========================================

        if prediction.lower() == "positive":
            st.success(f"😊 Sentiment: Positive")
            st.write(f"Confidence Score: {confidence:.2f}")
            st.balloons()
        else:
            st.error(f"😞 Sentiment: Negative")
            st.write(f"Confidence Score: {confidence:.2f}")
            st.snow()
