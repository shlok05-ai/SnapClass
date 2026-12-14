import os
from typing import Any
import streamlit as st
from supabase import create_client, Client

from src.database.local_db import LocalSupabaseClient

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def _get_secret(key: str) -> str | None:
    """Read a credential from environment/.env first, then Streamlit secrets."""
    value = os.getenv(key)
    if value:
        return value
    try:
        return st.secrets[key]
    except Exception:
        return None


SUPABASE_URL = _get_secret("SUPABASE_URL")
SUPABASE_KEY = _get_secret("SUPABASE_KEY")

IS_LOCAL_DB = (
    not SUPABASE_URL
    or not SUPABASE_KEY
    or SUPABASE_URL.startswith("your_")
    or SUPABASE_KEY.startswith("your_")
)

if IS_LOCAL_DB:
    supabase: Any = LocalSupabaseClient()
else:
    supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)