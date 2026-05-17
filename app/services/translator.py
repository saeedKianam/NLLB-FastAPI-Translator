# app/services/translator.py

import os
import asyncio
from typing import Optional

import ctranslate2
from transformers import AutoTokenizer

from app.core.config import settings

translator: Optional[ctranslate2.Translator] = None
tokenizers: dict[str, AutoTokenizer] = {}


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def get_model_path(settings_obj) -> str:
    model_name_safe = settings_obj.nllb_model_name.replace("/", "--")
    return os.path.join(
        settings_obj.models_volume_path,
        model_name_safe,
        settings_obj.model_precision,
    )


def get_tokenizer_candidates(settings_obj) -> list[str]:
    model_name_safe = settings_obj.nllb_model_name.replace("/", "--")
    return [
        os.path.join(settings_obj.models_volume_path, settings_obj.common_tokenizer_path),
        os.path.join(settings_obj.models_volume_path, model_name_safe),
    ]


# ---------------------------------------------------------------------------
# Tokenizer loader
# ---------------------------------------------------------------------------

def get_tokenizer(lang: str) -> AutoTokenizer:
    """Return a cached tokenizer initialised for *lang* as source language."""
    cache_key = lang if lang else "_"

    if cache_key not in tokenizers:
        candidates = get_tokenizer_candidates(settings)
        tokenizer_path = next((p for p in candidates if os.path.isdir(p)), None)

        if tokenizer_path is None:
            raise FileNotFoundError(
                f"No tokenizer folder found among candidates: {candidates}"
            )

        kwargs = {"src_lang": lang} if lang else {}
        tokenizers[cache_key] = AutoTokenizer.from_pretrained(tokenizer_path, **kwargs)

    return tokenizers[cache_key]


# ---------------------------------------------------------------------------
# Model loader
# ---------------------------------------------------------------------------

def create_translator(settings_obj=None) -> None:
    """Load the CTranslate2 model into the global *translator*."""
    global translator
    settings_obj = settings_obj or settings
    device_str = "cuda" if settings_obj.model_device >= 0 else "cpu"

    model_path = get_model_path(settings_obj)
    print("CTranslate2 model path:", model_path)

    if not os.path.isdir(model_path):
        raise FileNotFoundError(f"CTranslate2 model folder not found: {model_path}")

    try:
        translator = ctranslate2.Translator(
            model_path,
            device=device_str,
            compute_type=str(settings_obj.model_precision),
        )
        print("Translator loaded successfully from:", model_path)
    except Exception as e:
        translator = None
        raise RuntimeError("Failed to load translator: " + str(e)) from e


# ---------------------------------------------------------------------------
# Synchronous batch translation
# ---------------------------------------------------------------------------

def translate_text_sync(text: str, source_lang: str, target_lang: str) -> str:
    """Translate *text* from *source_lang* to *target_lang* (blocking)."""
    src_tok = get_tokenizer(source_lang)
    tgt_tok = get_tokenizer(target_lang)

    lines = text.splitlines()
    if not lines:
        return "\n"

    non_empty_indices = [i for i, line in enumerate(lines) if line.strip()]
    lines_to_translate = [lines[i] for i in non_empty_indices]

    if not lines_to_translate:
        return "\n".join(lines)

    source_tokens = [
        src_tok.convert_ids_to_tokens(src_tok.encode(line))
        for line in lines_to_translate
    ]
    target_prefix = [[target_lang]] * len(lines_to_translate)

    results = translator.translate_batch(
        source_tokens,
        target_prefix=target_prefix,
        beam_size=4,
        batch_type="tokens",
        max_input_length=400,
        max_decoding_length=200,
    )

    translated_map: dict[str, str] = {}
    for original_line, result in zip(lines_to_translate, results):
        if result and result.hypotheses:
            token_ids = tgt_tok.convert_tokens_to_ids(result.hypotheses[0][1:])
            translated_map[original_line] = tgt_tok.decode(
                token_ids, skip_special_tokens=True
            )
        else:
            translated_map[original_line] = ""

    output_lines = [
        translated_map.get(line, "") if line.strip() else ""
        for line in lines
    ]
    return "\n".join(output_lines)


# ---------------------------------------------------------------------------
# Streaming translation
# ---------------------------------------------------------------------------

def stream_translate_line(text: str, source_lang: str, target_lang: str):
    """Yield decoded text chunks for a single line, token by token."""
    src_tok = get_tokenizer(source_lang)
    tgt_tok = get_tokenizer(target_lang)

    tokens = src_tok.convert_ids_to_tokens(src_tok.encode(text))

    stream = translator.generate_tokens(
        tokens,
        target_prefix=[target_lang],
        max_decoding_length=200,
        return_log_prob=False,
    )

    generated_tokens: list[str] = []
    prev_text = ""

    for step in stream:
        if step.token == "</s>":
            break
        if step.token == target_lang:
            continue

        generated_tokens.append(step.token)
        current_text = tgt_tok.decode(
            tgt_tok.convert_tokens_to_ids(generated_tokens)
        )
        new_part = current_text[len(prev_text):]
        prev_text = current_text

        if new_part:
            yield new_part


async def stream_translate(text: str, source_lang: str, target_lang: str):
    """Async generator that streams the translation line by line."""
    lines = text.splitlines()

    for index, line in enumerate(lines):
        if index > 0:
            yield "\n"

        if not line.strip():
            continue

        for chunk in stream_translate_line(line, source_lang, target_lang):
            yield chunk


# ---------------------------------------------------------------------------
# Async wrapper
# ---------------------------------------------------------------------------

async def translate_text(text: str, source_lang: str, target_lang: str) -> str:
    """Non-blocking wrapper around :func:`translate_text_sync`."""
    return await asyncio.to_thread(translate_text_sync, text, source_lang, target_lang)
