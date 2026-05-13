# TrustIQ – Fake News Detection System

TrustIQ is an AI-powered Fake News Detection System that takes news article text as input and predicts whether it is REAL or FAKE with a confidence score.

## Features
- **Modern UI**: Clean and modern dashboard-style interface.
- **Machine Learning**: Powered by Scikit-learn using Logistic Regression and TF-IDF feature extraction.
- **NLP**: Uses NLTK for text preprocessing (tokenization, stopword removal, lemmatization).
- **Admin Portal**: Allows administrators to upload new datasets to retrain the model dynamically.

## Project Structure
```
TrustIQ/
│
├── frontend/             # HTML, CSS, JS
│   ├── index.html        # Main user portal
│   ├── admin.html        # Admin portal
│   ├── style.css         # Styling (Modern, Glassmorphism)
│   └── script.js         # Frontend Logic (API Integration)
│
├── backend/              # Python API & ML Models
│   ├── app.py            # Flask API Server
│   ├── train.py          # Script to train ML Model
│   ├── preprocessing.py  # NLP text preprocessing
│   ├── model.pkl         # Trained ML Model (Generated after training)
│   └── vectorizer.pkl    # TF-IDF Vectorizer (Generated after training)
│
├── dataset/              # Datasets
│   └── sample_data.csv   # Structured Dataset (title, full_text, label)
│
├── requirements.txt      # Python Dependencies
└── README.md             # Run Instructions
```

## Setup Instructions

### 1. Prerequisites
Ensure you have Python 3.8+ installed on your system.

### 2. Install Dependencies
Open a terminal in the project root directory and run:
```bash
pip install -r requirements.txt
```

### 3. Run the Backend API Server
Navigate to the root directory and run the Flask application:
```bash
python backend/app.py
```
*Note: The NLTK required resources (punkt, stopwords, wordnet) will be automatically downloaded the first time you run the backend.*
The API will start at `http://127.0.0.1:5000`.

### 4. Open the Web Application
You can access the application by simply opening `http://127.0.0.1:5000` in your web browser. 
The Flask backend will automatically serve the frontend files.

## Usage Guide
1. **User Portal**: Paste a news article into the text area and click "Check News".
2. **Admin Portal**: Access the Admin Portal from the navigation bar. The default password is `admin123`. Upload a CSV file with `full_text` and `label` columns (0=Real, 1=Fake) and click "Retrain Model" to train the model on new data.
