# app/api/endpoints/translate.py

from fastapi import APIRouter, HTTPException
from starlette.responses import StreamingResponse

from app.models.schemas import TranslateRequest, TranslateResponse
from app.services.translator import translate_text, stream_translate
from app.services.constants import NLLB_SUPPORTED_LANGUAGES

router = APIRouter()


@router.post("/translate", response_model=TranslateResponse)
async def perform_translation(request: TranslateRequest):
    try:
        translated = await translate_text(
            request.text,
            request.source_lang,
            request.target_lang,
        )
        return TranslateResponse(
            translated_text=translated,
            source_lang_detected=request.source_lang or "user-specified",
            target_lang=request.target_lang,
        )
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=f"Translation service unavailable: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Translation error: {e}")


@router.post("/translate_stream")
async def perform_translation_stream(request: TranslateRequest):
    try:
        async def generator():
            async for token in stream_translate(
                request.text,
                request.source_lang,
                request.target_lang,
            ):
                yield token

        return StreamingResponse(generator(), media_type="text/plain")
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=f"Translation service unavailable: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Translation error: {e}")


@router.get("/languages")
async def list_supported_languages():
    """Return all supported NLLB language codes and their names."""
    return NLLB_SUPPORTED_LANGUAGES
