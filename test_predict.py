import joblib

# Load the saved model
model_data = joblib.load("models/fake_news_pipeline.joblib")
pipeline, le = model_data["pipeline"], model_data["label_encoder"]

# Test on a new example
sample = "Aliens discovered in the ocean"
pred = pipeline.predict([sample])[0]
print("Predicted label:", le.inverse_transform([pred])[0])
