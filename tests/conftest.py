"""Felles testoppsett: miljøet må være satt før app.config importeres."""
import os

os.environ["EMBED_BACKEND"] = "hash"
os.environ["ACCESS_CODE"] = "test-kode-123"
os.environ["NO_PROXY"] = "127.0.0.1,localhost"
os.environ["no_proxy"] = "127.0.0.1,localhost"
for key in ("DATABASE_URL", "SONIOX_API_KEY", "LLM_API_KEY"):
    os.environ.pop(key, None)
