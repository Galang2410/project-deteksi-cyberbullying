from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

MODEL_PATH = "saved_indobert_baseline"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

labels = ["non_cyberbullying", "cyberbullying"]

def predict(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    outputs = model(**inputs)

    probs = torch.softmax(outputs.logits, dim=1)
    pred = torch.argmax(probs).item()
    confidence = probs[0][pred].item()

    return {
        "label": labels[pred],
        "confidence": float(confidence)
    }


if __name__ == "__main__":
    print(predict("dasar lu goblok banget"))
