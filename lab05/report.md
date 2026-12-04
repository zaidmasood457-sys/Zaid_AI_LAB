# Laboratory 5 Report — Model Deployment with FastAPI & HTML Frontend

**Course:** Introduction to Artificial Intelligence (AI–101L)  
**Files:** `main.py`, `index.html`, `Mymdoel.pkl`, `report.md`

---

## Architecture
- **Model (`Mymdoel.pkl`):** Serialized `LogisticRegression` classifier trained on 6 features: `['Age', 'BMI', 'BloodPressure', 'Insulin', 'Glucose', 'DiabetesPedigreeFunction']`.
- **Backend (`main.py`):** FastAPI service exposing `GET /`, `GET /health`, and `POST /predict` (with CORS enabled for local frontend requests).
- **Frontend (`index.html`):** Browser form collecting the 6 numeric inputs and sending a JSON `POST` request to `http://localhost:8000/predict`.

---

## Verified Endpoint Results
- **`GET /`** $\rightarrow$ `200 OK`: `{"message": "Diabetes API is Running. /docs for API documentation."}`
- **`GET /health`** $\rightarrow$ `200 OK`: `{"status": "ok"}`
- **`POST /predict` (Low-risk sample: Glucose=95, BP=70, Insulin=80, BMI=23.5, DPF=0.2, Age=25)**  
  $\rightarrow$ `200 OK`: `{"predicted_label": 0, "prediction": "Not Diabetic", "probability": 0.037}`
- **`POST /predict` (High-risk sample: Glucose=185, BP=88, Insulin=220, BMI=36.2, DPF=0.85, Age=52)**  
  $\rightarrow$ `200 OK`: `{"predicted_label": 1, "prediction": "Diabetic", "probability": 0.933}`

---

## How to Run
```bash
cd /home/mark/Desktop/AIlabs/lab05
/home/mark/.gemini/antigravity/scratch/AI_Labs/.venv/bin/python -m uvicorn main:app --reload --port 8000
```
Then open `index.html` in a browser or visit `http://localhost:8000/docs`.
