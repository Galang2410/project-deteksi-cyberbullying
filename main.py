from fastapi import FastAPI
from pydantic import BaseModel
from inference import predict

app = FastAPI()

class TextIn(BaseModel):
    text: str

@app.get("/")
def root():
    return {"status": "API Cyberbullying aktif"}

@app.post("/predict")
def classify(data: TextIn):
    result = predict(data.text)
    return result
