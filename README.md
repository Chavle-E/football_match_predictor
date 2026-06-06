# ⚽ EPL Match Result Predictor — Model Serving with MLflow & FastAPI

ინგლისის პრემიერ-ლიგის (EPL) მატჩის შედეგის პროგნოზირება —
**Home Win / Draw / Away Win** (multi-class classification).

ეს არის ML პროექტის სრული ციკლის დასკვნითი ეტაპი (Assignment 3):

```
Idea  →  Dataset  →  EDA  →  Model  →  MLflow  →  FastAPI  →  Prediction
(დავ. 1)  (დავ. 2)  (დავ. 2)  (აქ)    (აქ)       (აქ)        (აქ)
```

წინა დავალებებში შემუშავდა იდეა (დავ. 1) და EDA + smart baseline (დავ. 2,
51.3% accuracy). ამ დავალებაში baseline გადაკეთდა **Logistic Regression**
მოდელად, დაილოგა **MLflow**-ით და მოემსახურა **FastAPI**-ით.

---

## 📊 მონაცემები

| | |
|---|---|
| წყარო | football-data.co.uk (GitHub mirror) |
| სეზონები | 2021-22, 2022-23, 2023-24 |
| მატჩები | 1,140 (760 train + 380 test) |
| Target | `FTR` — H (Home Win) / D (Draw) / A (Away Win) |

---

## 🧠 მოდელი

**Multinomial Logistic Regression** (`scikit-learn`), 10 feature-ით, რომლებიც
გამოითვლება გუნდების ისტორიული სტატისტიკიდან (win rate, საშ. გოლები სახლში/გასვლაზე,
ძალთა სხვაობა). სტატისტიკა ითვლება **მხოლოდ train მონაცემებზე** (data leakage-ის გარეშე).

### შედეგები (test = 2023-24 სეზონი)

| მოდელი | Accuracy |
|---|---|
| Random (შემთხვევითი) | ~33% |
| Naive baseline (ყოველთვის "H") | 46.1% |
| **Logistic Regression** | **50.3%** |

F1 (macro): 0.49 · Log Loss: 1.03

---

## 📁 პროექტის სტრუქტურა

```
football-match-predictor/
├── data/                     # EPL CSV მონაცემები (3 სეზონი)
├── src/
│   ├── data_loader.py        # მონაცემების ჩატვირთვა + train/test split
│   ├── features.py           # feature engineering (train + serve საერთო)
│   ├── train.py              # ვარჯიში + MLflow logging
│   └── api.py                # FastAPI სერვისი (POST /predict)
├── models/                   # გენერირებული მოდელი + artifacts
├── download_data.py          # მონაცემების (ხელახლა) ჩამოტვირთვა
├── requirements.txt
├── Dockerfile.api            # (Bonus) FastAPI კონტეინერი
├── Dockerfile.mlflow         # (Bonus) MLflow UI კონტეინერი
├── docker-compose.yml        # (Bonus) ორივეს ერთად გაშვება
└── README.md
```

---

## 🚀 გაშვების ინსტრუქცია

### 1. გარემოს მომზადება

```bash
# ვირტუალური გარემო (რეკომენდებული)
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# დამოკიდებულებები
pip install -r requirements.txt
```

### 2. მონაცემები

მონაცემები უკვე შედის repo-ში (`data/`). საჭიროების შემთხვევაში თავიდან ჩამოსატვირთად:

```bash
python download_data.py
```

### 3. მოდელის ვარჯიში + MLflow logging

```bash
python -m src.train
```

ეს:
- ქმნის MLflow **experiment**-ს `epl-match-prediction`
- ლოგავს **parameters**-ს (model_type, C, solver, n_features, ...)
- ლოგავს **metrics**-ს (accuracy, f1_macro, log_loss, naive_baseline)
- ლოგავს **მოდელს** (`mlflow.sklearn.log_model`)
- ინახავს მოდელს `models/model.joblib`-ში (API-სთვის)

### 4. MLflow UI-ს ნახვა

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
გახსენით **http://localhost:5000**

### 5. FastAPI სერვისის გაშვება

```bash
uvicorn src.api:app --reload
```
- Swagger UI: **http://localhost:8000/docs**
- Health: **http://localhost:8000/health**

---

## 🔮 პროგნოზის მაგალითი

### Swagger UI-დან
გახსენით `http://localhost:8000/docs` → `POST /predict` → "Try it out".

### curl-ით
```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"home_team": "Man City", "away_team": "Liverpool"}'
```

### პასუხი
```json
{
  "home_team": "Man City",
  "away_team": "Liverpool",
  "prediction": "H",
  "prediction_label": "Home Win",
  "probabilities": { "H": 0.574, "D": 0.197, "A": 0.229 }
}
```

ხელმისაწვდომი გუნდების სია: `GET /teams`.

---

## 🐳 Docker (Bonus)

ორი დამოუკიდებელი კონტეინერი — FastAPI სერვისი + MLflow UI:

```bash
docker compose up --build
```
- FastAPI: **http://localhost:8000/docs**
- MLflow UI: **http://localhost:5000**

ცალ-ცალკე გაშვება:
```bash
# FastAPI service
docker build -f Dockerfile.api -t epl-api .
docker run -p 8000:8000 epl-api

# MLflow UI
docker build -f Dockerfile.mlflow -t epl-mlflow .
docker run -p 5000:5000 epl-mlflow
```

---

## 📡 API Endpoints

| Method | Path | აღწერა |
|---|---|---|
| GET | `/` | სერვისის info |
| GET | `/health` | health check |
| GET | `/teams` | ხელმისაწვდომი გუნდები |
| POST | `/predict` | მატჩის შედეგის პროგნოზი |

---

## 👤 ავტორი

გურამ ჩავლეშვილი · Machine Learning კურსი · 2026
