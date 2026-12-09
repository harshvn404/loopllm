import os

import psycopg
from dotenv import load_dotenv


def get_database_url() -> str:
    load_dotenv()
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        raise RuntimeError("DATABASE_URL is required (set it in .env)")
    return url


def connect(database_url: str | None = None) -> psycopg.Connection:
    return psycopg.connect(database_url or get_database_url())
