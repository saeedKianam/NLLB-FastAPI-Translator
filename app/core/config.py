# app/core/config.py

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    nllb_model_name: str = "facebook/nllb-200-distilled-600M"
    model_device: int = -1  # -1 => CPU, >=0 => GPU index
    models_volume_path: str = "./nllb_models"
    common_tokenizer_path: str = "common_tokenizer"
    local_models_path: str = "./nllb_models"
    use_local_model: bool = True
    model_precision: str = "float16"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


settings = Settings()
