"""Henter embedding-modellen til MODEL_DIR. Kjøres når Docker-bildet bygges,
slik at oppstart i Railway ikke er avhengig av en nedlasting."""
import os
import sys

from app.kb.embed import download_model

model_dir = os.environ.get("MODEL_DIR", "/app/models")
repo = os.environ.get("EMBED_REPO", "Xenova/multilingual-e5-small")
filename = os.environ.get("EMBED_FILE", "onnx/model_quantized.onnx")

found = download_model(model_dir, repo, filename)
if not found:
    print("Fant ingen embedding-modell å laste ned.", file=sys.stderr)
    sys.exit(1)
print(f"Modell klar: {found[2]} → {found[0]}")
