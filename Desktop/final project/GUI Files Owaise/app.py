# -*- coding: utf-8 -*-
import streamlit as st
import pandas as pd
import numpy as np
import re
import spacy
import emoji
import pickle
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, MultiLabelBinarizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from collections import defaultdict

# Custom transformer to handle MultiLabelBinarizer
class MultiLabelBinarizerTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, classes=None):
        self.classes = classes
        self.mlb = MultiLabelBinarizer(classes=classes)
        
    def fit(self, X, y=None):
        self.mlb.fit(X)
        return self
        
    def transform(self, X):
        return self.mlb.transform(X)

# Load necessary components
@st.cache_resource
def load_components():
    # Load the TF-IDF vectorizer
    with open('tfidf_vectorizer.pkl', 'rb') as f:
        tfidf = pickle.load(f)
    
    # Load the OneHotEncoder for EmotionDirectedAt
    with open('onehot_encoder.pkl', 'rb') as f:
        onehot = pickle.load(f)
    
    # Load the MultiLabelBinarizer
    with open('mlb.pkl', 'rb') as f:
        mlb = pickle.load(f)
    
    # Load the SVM model
    with open('svm_model.pkl', 'rb') as f:
        svm_model = pickle.load(f)
    
    # Load the brand classes
    with open('brands_columns.pkl', 'rb') as f:
        brands_columns = pickle.load(f)
    
    return tfidf, onehot, mlb, svm_model, brands_columns

# Initialize components
tfidf, onehot, mlb, svm_model, brands_columns = load_components()
nlp = spacy.load('en_core_web_sm', disable=['parser', 'ner'])
analyzer = SentimentIntensityAnalyzer()

# Define brand list (same as in original code)
brands = ['iPhone', 'iPad', 'Google', 'Android', 'Apple', 'Verizon']

# Text cleaning function (same as in original code)
def clean_tweets(text):
    text = text.lower()
    text = emoji.replace_emoji(text, replace='')  # strip emojis
    text = re.sub(r'http\S+|www\.\S+', '', text)  # strip URLs
    text = re.sub(r'@\w+', '', text)              # strip mentions
    text = re.sub(r'#\w+', '', text)              # strip hashtags
    text = re.sub(r'[^a-z\s]', ' ', text)         # keep letters only
    text = re.sub(r'\s+', ' ', text).strip()      # normalize spaces
    return text

# Lemmatization function 
def lemmatize(text):
    doc = nlp(text)
    return ' '.join(tok.lemma_ for tok in doc if not tok.is_stop)

# Brand extraction function 
def extract_brands(tweet):
    mentioned_brands = []
    for brand in brands:
        if brand.lower() in tweet.lower():
            mentioned_brands.append(brand)
    if not mentioned_brands:
        mentioned_brands.append('none')
    return mentioned_brands

# Function to predict sentiment
def predict_sentiment(text, selected_brand="Auto-detect"):
    # Create a DataFrame with the input text
    data = pd.DataFrame({
        'tweetText': [text],
        'lemmaText': [lemmatize(clean_tweets(text))],
        'mentionedBrands': [extract_brands(text)]
    })
    
    # Apply VADER sentiment analysis
    vader_scores = analyzer.polarity_scores(text)
    data['neg'] = vader_scores['neg']
    data['neu'] = vader_scores['neu']
    data['pos'] = vader_scores['pos']
    data['compound'] = vader_scores['compound']
    
    # Determine the brand to use
    if selected_brand == "Auto-detect":
        detected_brand = "not applicable"
        for brand in brands:
            if brand.lower() in text.lower():
                detected_brand = brand
                break
    else:
        detected_brand = selected_brand
    
    data['EmotionDirectedAt'] = detected_brand
    
    # Transform each feature separately to match training
    # 1. Transform text using TF-IDF
    tfidf_features = tfidf.transform(data['lemmaText'])
    
    # 2. Transform EmotionDirectedAt using OneHotEncoder
    emotion_features = onehot.transform(data[['EmotionDirectedAt']])
    
    # 3. Transform mentionedBrands using MultiLabelBinarizer
    brand_features = mlb.transform(data['mentionedBrands'])
    
    # 4. Get VADER features
    vader_features = data[['neg', 'neu', 'pos', 'compound']].values
    
    # Combine all features
    features = np.hstack([
        tfidf_features.toarray(),
        vader_features,
        emotion_features.toarray(),
        brand_features
    ])
    
    # Make prediction
    prediction = svm_model.predict(features)
    
    return prediction[0], detected_brand, data['compound'][0]

# Streamlit app layout
def main():
    st.set_page_config(page_title="Brand Sentiment Analyzer", page_icon=":speech_balloon:")
    
    # Custom CSS for styling
    st.markdown("""
    <style>
    .main {
        background-color: #f5f5f5;
    }
    .stTextInput>div>div>input {
        background-color: #ffffff;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        border-radius: 5px;
        border: none;
        padding: 10px 24px;
        cursor: pointer;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
    .result-box {
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0px;
        background-color: #ffffff;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .positive {
        color: #2e7d32;
    }
    .negative {
        color: #c62828;
    }
    .neutral {
        color: #1565c0;
    }
    .cant-tell {
        color: #6a1b9a;
    }
    </style>
    """, unsafe_allow_html=True)
    
    st.title("Brand Sentiment Analysis")
    st.markdown("""
    Analyze emotions directed at brands or products in social media text. 
    This tool can detect positive, negative, or neutral sentiment toward specific brands.
    """)
    
    # Input section
    with st.container():
        st.subheader("Enter your text")
        user_input = st.text_area("Paste your tweet, review, or any text about a brand/product:", 
                                height=150,
                                placeholder="e.g., 'I love my new iPhone! The camera is amazing.'")
        
        # Optional brand selection
        st.markdown("**Optional:** Select a brand if not automatically detected")
        selected_brand = st.selectbox("Brand/Product:", 
                                    ["Auto-detect"] + brands + ["Other"])
        
        analyze_button = st.button("Analyze Sentiment")
    
    # Results section
    if analyze_button and user_input:
        with st.spinner('Analyzing sentiment...'):
            try:
                # Make prediction
                prediction, detected_brand, vader_score = predict_sentiment(user_input, selected_brand)
                
                # Display results
                st.subheader("Analysis Results")
                
                with st.container():
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("**Detected Brand:**")
                        st.markdown(f"`{detected_brand if detected_brand else 'Not detected'}`")
                        
                    with col2:
                        st.markdown("**VADER Sentiment Score:**")
                        st.markdown(f"`{vader_score:.2f}`")
                
                # Determine emotion class and color
                emotion_classes = {
                    "Positive emotion": "positive",
                    "Negative emotion": "negative",
                    "No emotion toward brand or product": "neutral",
                    "I can't tell": "cant-tell"
                }
                
                emotion_class = emotion_classes.get(prediction, "")
                
                # Display prediction with appropriate styling
                st.markdown("**Predicted Emotion:**")
                st.markdown(f"""
                <div class="result-box">
                    <h3 class="{emotion_class}">{prediction}</h3>
                </div>
                """, unsafe_allow_html=True)
                
                # Interpretation guide
                st.markdown("**Interpretation Guide:**")
                with st.expander("What do these results mean?"):
                    st.markdown("""
                    - **Positive emotion**: Clearly positive sentiment about the brand/product
                    - **Negative emotion**: Clearly negative sentiment about the brand/product
                    - **No emotion toward brand or product**: Neutral or no clear sentiment
                    - **I can't tell**: Ambiguous or unclear sentiment
                    
                    The VADER score ranges from -1 (most negative) to +1 (most positive).
                    """)
            except Exception as e:
                st.error(f"An error occurred during prediction: {str(e)}")
    
    # Example section
    with st.expander("Click to see example inputs"):
        st.markdown("""
        Try these examples:
        
        1. "This new iPhone is amazing! The camera is incredible."  
           *(Should detect: iPhone, Positive emotion)*
           
        2. "Had a terrible experience with Google support."  
           *(Should detect: Google, Negative emotion)*
           
        3. "The iPad Pro is too expensive for what it offers."  
           *(Should detect: iPad, Negative emotion)*
           
        4. "Android has some great new features in its latest update."  
           *(Should detect: Android, Positive emotion)*
        """)

if __name__ == "__main__":
    main()