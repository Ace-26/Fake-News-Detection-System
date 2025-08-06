from fastapi import FastAPI, Form
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import joblib

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Use ["http://127.0.0.1:8080"] in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load('Fake_News_Detection_Model.pkl')
vectorizer = joblib.load('Tfidf_Vectorizer.pkl')

@app.post("/predict/")
def predict_news(text: str = Form(...)):
        vector = vectorizer.transform([text])
        prediction = model.predict(vector)
        return {"result": "Fake News" if prediction[0] == 0 else "Real News"}
