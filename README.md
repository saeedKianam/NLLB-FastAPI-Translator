# NLLB Translation API

A fast, self-hosted REST API for machine translation, powered by Meta's [NLLB-200](https://ai.meta.com/research/no-language-left-behind/) model and served with FastAPI. Supports **200+ languages**, streaming responses, and quantized inference via CTranslate2.

---

## Features

- **200+ languages** — covers low-resource languages most commercial APIs don't
- **Streaming** — token-by-token response via `/translate_stream`
- **Quantized inference** — INT8/FP16 via CTranslate2 for fast CPU/GPU inference
- **Batch translation** — line-by-line batching with preserved whitespace
- **Docker ready** — separate CPU and GPU Dockerfiles included
- **OpenAPI docs** — auto-generated at `/docs`

---

## Project Structure

```
.
├── app/
│   ├── api/
│   │   └── endpoints/
│   │       └── translate.py      # Route handlers
│   ├── core/
│   │   └── config.py             # Settings (pydantic-settings)
│   ├── models/
│   │   └── schemas.py            # Request / response schemas
│   ├── services/
│   │   ├── translator.py         # CTranslate2 + tokenizer logic
│   │   └── constants.py          # Supported language codes
│   └── main.py                   # FastAPI app + lifespan
├── prepare_nllb_models.py        # One-time model conversion script
├── client.py                     # Example streaming client
├── Dockerfile.cpu
├── Dockerfile.gpu
├── pyproject.toml
└── .env.example
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install poetry
poetry install
```

### 2. Download and convert the model

```bash
python prepare_nllb_models.py
```

This downloads `facebook/nllb-200-distilled-600M` from Hugging Face and converts it to a quantized CTranslate2 format under `./nllb_models/`.

### 3. Configure

```bash
cp .env.example .env
# Edit .env if needed (e.g. set MODEL_DEVICE=0 for GPU)
```

### 4. Run

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

API docs will be available at [http://localhost:8000/docs](http://localhost:8000/docs).

---

## Docker

**CPU:**
```bash
docker build -f Dockerfile.cpu -t nllb-api .
docker run -p 8000:8000 -v $(pwd)/nllb_models:/app/nllb_models nllb-api
```

**GPU:**
```bash
docker build -f Dockerfile.gpu -t nllb-api-gpu .
docker run --gpus all -p 8000:8000 -v $(pwd)/nllb_models:/app/nllb_models nllb-api-gpu
```

---

## API Reference

### `POST /translate`

Translate a full text block. Returns a JSON response.

**Request:**
```json
{
  "text": "Hello, how are you?",
  "source_lang": "eng_Latn",
  "target_lang": "fra_Latn"
}
```

**Response:**
```json
{
  "translated_text": "Bonjour, comment allez-vous ?",
  "source_lang_detected": "eng_Latn",
  "target_lang": "fra_Latn"
}
```

---

### `POST /translate_stream`

Same request body as `/translate`. Returns a streaming plain-text response, yielding tokens as they are generated.

---

### `GET /languages`

Returns a dictionary of all supported language codes and their names.

---

## Language Codes

Language codes follow the NLLB format: `{language}_{script}`, e.g. `eng_Latn`, `fra_Latn`, `pes_Arab`, `zho_Hans`.

Common aliases like `"persian"`, `"french"`, `"german"` are also accepted. See [`app/services/constants.py`](app/services/constants.py) for the full list.

---

## Tech Stack

| Component | Library |
|---|---|
| Web framework | [FastAPI](https://fastapi.tiangolo.com/) |
| Inference engine | [CTranslate2](https://github.com/OpenNMT/CTranslate2) |
| Tokenizer | [Hugging Face Transformers](https://github.com/huggingface/transformers) |
| Translation model | [NLLB-200-distilled-600M](https://huggingface.co/facebook/nllb-200-distilled-600M) |
| Settings | [pydantic-settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/) |

---

## License

MIT
