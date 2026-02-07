# Emotion Model

Predict emotions from English text using a pre-trained DistilRoBERTa model. Includes a REST API with API key authentication for deployment.

## Supported Emotions

- **anger** 🤬
- **disgust** 🤢
- **fear** 😨
- **joy** 😀
- **neutral** 😐
- **sadness** 😭
- **surprise** 😲

## Setup

```bash
pip install -r requirements.txt
```

> First run will download the model (~300MB) from Hugging Face.

---

## Deployment (API with API Key)

### 1. Configure API Key

```bash
cp .env.example .env
# Edit .env and set a secure API_KEY
```

Example `.env`:
```
API_KEY=your-secret-api-key-here
HOST=0.0.0.0
PORT=8000
```

### 2. Run the API

```bash
python run_api.py
```

Or with uvicorn directly:
```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

### 3. API Usage

**Health check** (no auth):
```bash
curl http://localhost:8000/health
```

**Predict emotion** (requires `X-API-Key` header):
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-secret-api-key-here" \
  -d '{"text": "I am so happy today!", "top_k": 3}'
```

**GET request**:
```bash
curl "http://localhost:8000/predict?text=I%20hate%20this" \
  -H "X-API-Key: your-secret-api-key-here"
```

**Batch prediction**:
```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-secret-api-key-here" \
  -d '{"texts": ["Great!", "This is sad.", "Wow!"], "top_k": 1}'
```

### 4. Docker Deployment

```bash
docker build -t emotion-model .
docker run -p 8000:8000 -e API_KEY=your-secret-api-key emotion-model
```

### API Endpoints

| Method | Endpoint | Auth | Description |
|--------|----------|------|-------------|
| GET | `/health` | No | Health check |
| POST | `/predict` | API Key | Single text prediction |
| GET | `/predict?text=...` | API Key | Single text (query param) |
| POST | `/predict/batch` | API Key | Batch prediction |

**Test UI:** `http://localhost:8000/` – Simple web form to try the API.

Docs: `http://localhost:8000/docs` (Swagger UI)

---

## Python API (Local)

```python
from emotion_model import EmotionModel

model = EmotionModel()
emotion = model.get_emotion("I'm so happy today!")  # → "joy"
```

### Interactive CLI

```bash
python emotion_model.py
```

### Run Examples

```bash
python example_usage.py
```

---

## Model

Uses [j-hartmann/emotion-english-distilroberta-base](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base), trained on 6 diverse datasets with Ekman's basic emotions plus neutral.
