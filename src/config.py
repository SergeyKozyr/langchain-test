from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_name: str = "qwen2.5:latest"
    model_url: str = "http://localhost:11434/api"
    http_timeout: int = 15


settings = Settings()
