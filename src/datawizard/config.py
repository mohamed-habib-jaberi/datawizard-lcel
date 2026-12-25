"""Explicit configuration; offline commands never initialize a language model."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    model: str
    api_key: str
    max_iterations: int

    # Read environment settings and validate the agent iteration limit.
    @classmethod
    def from_env(cls, data_dir: str | None = None) -> "Settings":
        """Load environment settings, resolve the data directory, and validate the agent turn limit."""
        load_dotenv(Path.cwd() / ".env", override=False)
        limit = int(os.getenv("MAX_ITERATIONS", "8"))
        if not 1 <= limit <= 50:
            raise ValueError("MAX_ITERATIONS must be between 1 and 50.")
        return cls(
            Path(data_dir or os.getenv("DATA_DIR", "data")).resolve(),
            os.getenv("OPENAI_MODEL", ""),
            os.getenv("OPENAI_API_KEY", ""),
            limit,
        )

    # Check API settings and initialize the OpenAI chat model.
    def create_model(self):
        """Validate API configuration and create the chat model with bounded request retries."""
        if not self.api_key or not self.model:
            raise ValueError("Set OPENAI_API_KEY and OPENAI_MODEL in .env for model commands.")
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=self.model,
            api_key=self.api_key,
            temperature=0,
            timeout=60,
            max_retries=1,
            streaming=False,
        )
