# app/main.py

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.endpoints import translate
from app.core.config import settings
from app.services.translator import create_translator, translate_text_sync


@asynccontextmanager
async def lifespan(app: FastAPI):
    os.environ["HF_HOME"] = os.path.abspath(settings.models_volume_path)
    os.environ.pop("TRANSFORMERS_CACHE", None)

    print("Starting up — loading translation model...")
    try:
        create_translator(settings)

        # Warmup: run one silent translation so the first real request is fast
        print("Running warmup translation...")
        translate_text_sync("Hello.", "eng_Latn", "fra_Latn")
        print("Model ready.")
    except Exception as e:
        print(f"Startup error: {e}")
        raise

    yield

    print("Shutting down.")


app = FastAPI(
    title="NLLB Translation API",
    description="Fast, local machine translation powered by Meta's NLLB-200 model.",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(translate.router)


@app.get("/")
def read_root():
    return {"message": "NLLB Translation API is running. See /docs for usage."}
