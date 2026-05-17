# app/models/schemas.py

from pydantic import BaseModel, Field
from typing import Optional

# No Enum needed for languages here anymore
# We will use simple strings for flexibility

class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1)
    source_lang: Optional[str] = None # Accepts any string now
    target_lang: str = "pes_Arab" # Accepts any string, with a Persian default


class TranslateResponse(BaseModel):
    translated_text: str
    source_lang_detected: Optional[str] = None
    target_lang: str