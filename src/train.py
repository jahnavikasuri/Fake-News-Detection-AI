# src/train.py
import argparse
import os
import re
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import joblib

def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text)
    text = re.sub(r'<[^>]+>', ' ', text)             # remove HTML tags
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)     # remove punctuation
    text = text.lower()
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def find_column(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

def main(args):
    df = pd.read_csv(args.data_path)
    # Find text column
    text_candidates = ['text', 'content', 'article', 'headline', 'title', 'body']
    text_col = find_column(df, text_candidates)
    if text_col is None:
        # take first object dtype column that isn't a likely label
        obj_cols = [c for c in df.select_dtypes(include=['object']).columns if c.lower() not in ['label','class','target','truth']]
        if not obj_cols:
            raise ValueError("Couldn't find a text column automatically. Provide data with a 'text' column or use --text_col")
        text_col = obj_cols[0]

    # Find label column
    label_col = args.label_col or find_column(df, ['label','class','target','truth'])
    if label_col is None:
        # fallback: last column
        label_col = df.columns[-1]
        if label_col == text_col:
            raise ValueError("Couldn't locate a label column; pass one via --label_col")

    print(f"Using text column: '{text_col}', label column: '{label_col}'")

    df[text_col] = df[text_col].astype(str).apply(clean_text)
    X = df[text_col].values
    y_raw = df[label_col].astype(str).values

    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42
    )

    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=20000, ngram_range=(1,2), stop_words='english')),
        ('clf', LogisticRegression(max_iter=1000))
    ])

    print("Training model...")
    pipeline.fit(X_train, y_train)

    print("Evaluating on test set...")
    preds = pipeline.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, preds))
    print(classification_report(y_test, preds, target_names=le.classes_))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, preds))

    # Save pipeline + label encoder together
    os.makedirs(os.path.dirname(args.model_out) or '.', exist_ok=True)
    joblib.dump({'pipeline': pipeline, 'label_encoder': le}, args.model_out)
    print(f"Saved model to: {args.model_out}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', default='data/news.csv', help='Path to CSV dataset')
    parser.add_argument('--label_col', default=None, help='Name of the label column (optional)')
    parser.add_argument('--model_out', default='models/fake_news_pipeline.joblib', help='Where to save model')
    parser.add_argument('--test_size', type=float, default=0.2)
    args = parser.parse_args()
    main(args)
