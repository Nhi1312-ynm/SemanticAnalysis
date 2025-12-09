"""
Preprocessing module for Sentiment Analysis
Tiền xử lý dữ liệu văn bản
"""

import re
import string
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import LabelEncoder

# Stopwords tiếng Anh cơ bản
STOPWORDS = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're",
    "you've", "you'll", "you'd", 'your', 'yours', 'yourself', 'yourselves', 'he',
    'him', 'his', 'himself', 'she', "she's", 'her', 'hers', 'herself', 'it', "it's",
    'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which',
    'who', 'whom', 'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are',
    'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do',
    'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because',
    'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against',
    'between', 'into', 'through', 'during', 'before', 'after', 'above', 'below',
    'to', 'from', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again',
    'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all',
    'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not',
    'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will',
    'just', 'don', "don't", 'should', "should've", 'now', 'd', 'll', 'm', 'o',
    're', 've', 'y', 'ain', 'aren', "aren't", 'couldn', "couldn't", 'didn', "didn't",
    'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven', "haven't",
    'isn', "isn't", 'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn',
    "needn't", 'shan', "shan't", 'shouldn', "shouldn't", 'wasn', "wasn't", 'weren',
    "weren't", 'won', "won't", 'wouldn', "wouldn't"
}


def clean_text(text):
    """
    Làm sạch văn bản:
    - Chuyển thành chữ thường
    - Loại bỏ URL, mentions, hashtags
    - Loại bỏ emoji và ký tự đặc biệt
    - Loại bỏ số
    - Loại bỏ khoảng trắng thừa
    """
    if pd.isna(text):
        return ""
    
    text = str(text).lower()
    
    # Loại bỏ URL
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    
    # Loại bỏ mentions (@user)
    text = re.sub(r'@\w+', '', text)
    
    # Loại bỏ hashtags
    text = re.sub(r'#\w+', '', text)
    
    # Loại bỏ emoji
    emoji_pattern = re.compile("["
        u"\U0001F600-\U0001F64F"  # emoticons
        u"\U0001F300-\U0001F5FF"  # symbols & pictographs
        u"\U0001F680-\U0001F6FF"  # transport & map symbols
        u"\U0001F1E0-\U0001F1FF"  # flags
        u"\U00002702-\U000027B0"
        u"\U000024C2-\U0001F251"
        "]+", flags=re.UNICODE)
    text = emoji_pattern.sub(r'', text)
    
    # Loại bỏ dấu câu
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Loại bỏ số
    text = re.sub(r'\d+', '', text)
    
    # Loại bỏ khoảng trắng thừa
    text = ' '.join(text.split())
    
    return text


def remove_stopwords(text):
    """Loại bỏ stopwords"""
    words = text.split()
    filtered_words = [word for word in words if word not in STOPWORDS]
    return ' '.join(filtered_words)


def preprocess_text(text, remove_stops=True):
    """Pipeline tiền xử lý hoàn chỉnh"""
    text = clean_text(text)
    if remove_stops:
        text = remove_stopwords(text)
    return text


def map_sentiment_to_binary(sentiment):
    """
    Chuyển đổi sentiment thành nhãn nhị phân:
    - Positive, Joy, Love, Happiness, etc. -> 1 (Positive)
    - Negative, Anger, Sadness, Fear, etc. -> 0 (Negative)
    - Neutral -> có thể bỏ qua hoặc xử lý riêng
    """
    positive_sentiments = {
        'positive', 'joy', 'love', 'happiness', 'admiration', 'affection',
        'amusement', 'enjoyment', 'awe', 'contentment', 'elation', 'euphoria',
        'gratitude', 'hope', 'empowerment', 'compassion', 'tenderness',
        'enthusiasm', 'fulfillment', 'serenity', 'pride', 'kind', 'surprise',
        'acceptance', 'adoration', 'anticipation', 'calmness', 'excitement',
        'arousal', 'reverence'
    }
    
    negative_sentiments = {
        'negative', 'anger', 'sadness', 'fear', 'disgust', 'disappointed',
        'shame', 'bitter', 'confusion'
    }
    
    sentiment_lower = str(sentiment).lower().strip()
    
    if sentiment_lower in positive_sentiments:
        return 1  # Positive
    elif sentiment_lower in negative_sentiments:
        return 0  # Negative
    else:
        return 2  # Neutral


def map_sentiment_to_multiclass(sentiment):
    """
    Chuyển đổi sentiment thành 3 lớp:
    0: Negative
    1: Neutral  
    2: Positive
    """
    positive_sentiments = {
        'positive', 'joy', 'love', 'happiness', 'admiration', 'affection',
        'amusement', 'enjoyment', 'awe', 'contentment', 'elation', 'euphoria',
        'gratitude', 'hope', 'empowerment', 'compassion', 'tenderness',
        'enthusiasm', 'fulfillment', 'serenity', 'pride', 'kind', 'surprise',
        'acceptance', 'adoration', 'anticipation', 'calmness', 'excitement',
        'arousal', 'reverence'
    }
    
    negative_sentiments = {
        'negative', 'anger', 'sadness', 'fear', 'disgust', 'disappointed',
        'shame', 'bitter', 'confusion'
    }
    
    sentiment_lower = str(sentiment).lower().strip()
    
    if sentiment_lower in positive_sentiments:
        return 2  # Positive
    elif sentiment_lower in negative_sentiments:
        return 0  # Negative
    else:
        return 1  # Neutral


def prepare_features_tfidf(texts, max_features=5000, ngram_range=(1, 2)):
    """
    Trích xuất đặc trưng TF-IDF từ văn bản
    """
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=2,
        max_df=0.95
    )
    features = vectorizer.fit_transform(texts)
    return features, vectorizer


def prepare_features_count(texts, max_features=5000, ngram_range=(1, 2)):
    """
    Trích xuất đặc trưng Count Vector từ văn bản
    """
    vectorizer = CountVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=2,
        max_df=0.95
    )
    features = vectorizer.fit_transform(texts)
    return features, vectorizer


def load_and_preprocess_data(filepath):
    """
    Load và tiền xử lý dữ liệu từ file CSV
    """
    # Load data
    df = pd.read_csv(filepath)
    
    # Rename columns nếu cần
    if 'Text' in df.columns:
        df = df.rename(columns={'Text': 'text'})
    if 'Sentiment' in df.columns:
        df = df.rename(columns={'Sentiment': 'sentiment'})
    
    # Tiền xử lý text
    df['cleaned_text'] = df['text'].apply(preprocess_text)
    
    # Tạo nhãn nhị phân
    df['binary_label'] = df['sentiment'].apply(map_sentiment_to_binary)
    
    # Tạo nhãn đa lớp (3 classes)
    df['multiclass_label'] = df['sentiment'].apply(map_sentiment_to_multiclass)
    
    # Loại bỏ các hàng có text rỗng
    df = df[df['cleaned_text'].str.len() > 0]
    
    return df


if __name__ == "__main__":
    # Test preprocessing
    sample_text = "I love this product! It's amazing 😍 #happy @user123 https://example.com"
    print(f"Original: {sample_text}")
    print(f"Cleaned: {preprocess_text(sample_text)}")
