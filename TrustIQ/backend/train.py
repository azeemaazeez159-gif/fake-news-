import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pickle
import os
from preprocessing import preprocess_text

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, 'dataset', 'sample_data.csv')
MODEL_PATH = os.path.join(BASE_DIR, 'backend', 'model.pkl')
VECTORIZER_PATH = os.path.join(BASE_DIR, 'backend', 'vectorizer.pkl')

def train_model(dataset_path=DATASET_PATH):
    print(f"Loading dataset from {dataset_path}...")
    df = pd.read_csv(dataset_path)
    
    if 'full_text' not in df.columns or 'label' not in df.columns:
        raise ValueError("Dataset must contain 'full_text' and 'label' columns.")
    
    print("Preprocessing text data...")
    # Apply preprocessing to text
    df['clean_text'] = df['full_text'].apply(preprocess_text)
    
    X = df['clean_text']
    y = df['label'] # 0 = Real, 1 = Fake
    
    # Check if there is enough data
    if len(df) < 2:
        raise ValueError("Not enough data to train. Need at least 2 samples.")
        
    print("Vectorizing text using TF-IDF...")
    vectorizer = TfidfVectorizer(max_features=5000)
    X_vectors = vectorizer.fit_transform(X)
    
    # For very small datasets (like the sample), we might skip splitting if it's too small, 
    # but we'll try an 80/20 split if possible.
    try:
        X_train, X_test, y_train, y_test = train_test_split(X_vectors, y, test_size=0.2, random_state=42)
    except ValueError:
        # Fallback for extremely small sample datasets
        print("Dataset too small for train/test split. Using all data for training.")
        X_train, y_train = X_vectors, y
        X_test, y_test = X_vectors, y
    
    print("Training Logistic Regression model...")
    model = LogisticRegression()
    model.fit(X_train, y_train)
    
    # Evaluate
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Model trained successfully! Accuracy: {accuracy * 100:.2f}%")
    
    # Save the model and vectorizer
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
        
    with open(VECTORIZER_PATH, 'wb') as f:
        pickle.dump(vectorizer, f)
        
    print("Model and vectorizer saved to backend directory.")
    return accuracy

if __name__ == "__main__":
    train_model()
