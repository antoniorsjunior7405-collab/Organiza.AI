"""Loading local environment configuration."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SUPPORTED_PROVIDERS = {"ollama", "openai"}


def load_local_env(env_path: Path | None = None) -> None:
    """Load simple KEY=VALUE entries from .env without replacing existing vars."""
    path = env_path or PROJECT_ROOT / ".env"
    if not path.exists():
        return

    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"Formato inválido em {path}, linha {line_number}.")

        key, value = line.split("=", maxsplit=1)
        key = key.strip()
        value = value.strip()
        if not key:
            raise ValueError(f"Chave vazia em {path}, linha {line_number}.")

        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(key, value)


def get_ai_provider() -> str:
    """Return the selected AI provider, defaulting to free local Ollama."""
    provider = os.getenv("AI_PROVIDER", "ollama").strip().lower()
    if provider not in SUPPORTED_PROVIDERS:
        supported = ", ".join(sorted(SUPPORTED_PROVIDERS))
        raise ValueError(f"AI_PROVIDER deve ser um destes valores: {supported}.")
    return provider


def get_api_key() -> str | None:
    """Return the provider key, using a local placeholder for Ollama."""
    if get_ai_provider() == "ollama":
        return "ollama"
    key = os.getenv("OPENAI_API_KEY", "").strip()
    return key or None


def get_model() -> str:
    """Return the configured model name."""
    provider = get_ai_provider()
    default_model = "llama3.2" if provider == "ollama" else "gpt-4o-mini"
    model = os.getenv("AI_MODEL", "").strip()
    if not model and provider == "openai":
        model = os.getenv("OPENAI_MODEL", "").strip()
    return model or default_model


def get_base_url() -> str | None:
    """Return a custom API endpoint for the selected provider."""
    if get_ai_provider() == "ollama":
        return (
            os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1").strip()
            or "http://localhost:11434/v1"
        )
    return None
