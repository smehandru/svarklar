"""Embeddings for fagbasesøk.

Standard er multilingual-e5-small kjørt lokalt med ONNX Runtime på CPU. Den
ligger i samme prosess som resten av appen, så et søk koster ingen ekstra
nettverksrunde – det er poenget når hele budsjettet er noen hundre ms.

Hvis modellen ikke lar seg laste, kjører fagbasen videre på ren ordsøk (BM25).
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import time
from collections import OrderedDict

import numpy as np

log = logging.getLogger("svarklar.embed")

# (repo, modellfil) i prioritert rekkefølge; første som lar seg hente brukes.
FALLBACK_SOURCES = [
    ("Xenova/multilingual-e5-small", "onnx/model_quantized.onnx"),
    ("intfloat/multilingual-e5-small", "onnx/model.onnx"),
]


class Embedder:
    name = "none"
    dim = 0

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError


class HashEmbedder(Embedder):
    """Deterministisk tegn-n-gram-hash. Kun for utvikling og tester."""

    name = "hash-ngram-384"
    dim = 384

    def _one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for word in re.findall(r"\w+", text.lower()):
            padded = f"<{word}>"
            grams = [padded] + [padded[i:i + 3] for i in range(max(1, len(padded) - 2))]
            for gram in grams:
                h = int.from_bytes(hashlib.blake2b(gram.encode(), digest_size=8).digest(), "little")
                vec[h % self.dim] += 1.0 if (h >> 40) & 1 else -1.0
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm else vec

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._one(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    embed_passages = embed_queries


class OnnxE5Embedder(Embedder):
    dim = 384

    def __init__(self, model_path: str, tokenizer_path: str, name: str) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.name = name
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self._input_names = [i.name for i in self._session.get_inputs()]
        # Egen tokenizer per bruk: spørringer og dokumentbiter kjøres fra hver
        # sin tråd og har ulik makslengde.
        self._toks = {}
        for kind, max_len in (("query", 96), ("passage", 320)):
            tok = Tokenizer.from_file(tokenizer_path)
            pad_id = tok.token_to_id("<pad>")
            tok.enable_padding(pad_id=pad_id if pad_id is not None else 0, pad_token="<pad>")
            tok.enable_truncation(max_length=max_len)
            self._toks[kind] = tok
        probe = self._run(["query: test"], "query")
        self.dim = int(probe.shape[1])

    def _run(self, texts: list[str], kind: str) -> np.ndarray:
        enc = self._toks[kind].encode_batch(texts)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        feeds = {}
        for name in self._input_names:
            if name == "input_ids":
                feeds[name] = ids
            elif name == "attention_mask":
                feeds[name] = mask
            elif name == "token_type_ids":
                feeds[name] = np.zeros_like(ids)
        out = self._session.run(None, feeds)[0]
        if out.ndim == 3:  # (batch, tokens, dim) → gjennomsnitt over ekte tokens
            m = mask[:, :, None].astype(np.float32)
            out = (out * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-9, None)
        out = out.astype(np.float32)
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.clip(norms, 1e-9, None)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._run([f"query: {t}" for t in texts], "query")

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), 8):
            out.append(self._run([f"passage: {t}" for t in texts[i:i + 8]], "passage"))
        return np.concatenate(out) if out else np.zeros((0, self.dim), np.float32)


def download_model(model_dir: str, repo: str, filename: str) -> tuple[str, str, str] | None:
    """Henter modell + tokenizer til model_dir. Returnerer (modell, tokenizer, navn)."""
    from huggingface_hub import hf_hub_download

    sources = [(repo, filename)] + [s for s in FALLBACK_SOURCES if s != (repo, filename)]
    for src_repo, src_file in sources:
        target = os.path.join(model_dir, src_repo.replace("/", "__"))
        try:
            model_path = hf_hub_download(src_repo, src_file, local_dir=target)
            tok_path = hf_hub_download(src_repo, "tokenizer.json", local_dir=target)
            return model_path, tok_path, f"{src_repo}:{src_file}"
        except Exception as exc:
            log.warning("Kunne ikke hente %s/%s: %s", src_repo, src_file, type(exc).__name__)
    return None


def find_local_model(model_dir: str) -> tuple[str, str, str] | None:
    if not os.path.isdir(model_dir):
        return None
    for root, _dirs, files in os.walk(model_dir):
        onnx = [f for f in files if f.endswith(".onnx")]
        if not onnx:
            continue
        base = root
        for _ in range(3):  # tokenizer.json ligger i repo-roten
            tok = os.path.join(base, "tokenizer.json")
            if os.path.exists(tok):
                rel = os.path.relpath(os.path.join(root, onnx[0]), model_dir)
                return os.path.join(root, onnx[0]), tok, rel
            base = os.path.dirname(base)
    return None


def load_embedder(backend: str, model_dir: str, repo: str, filename: str) -> tuple[Embedder | None, str]:
    """Returnerer (embedder, statusmelding). Kaster aldri."""
    if backend == "none":
        return None, "Slått av (EMBED_BACKEND=none): kun ordsøk."
    if backend == "hash":
        return HashEmbedder(), "Utviklingsmodus: hash-embedding (ikke for reell bruk)."
    started = time.perf_counter()
    try:
        found = find_local_model(model_dir) or download_model(model_dir, repo, filename)
        if not found:
            return None, "Fant ikke embedding-modellen. Fagbasen bruker kun ordsøk."
        model_path, tok_path, name = found
        emb = OnnxE5Embedder(model_path, tok_path, name)
        t0 = time.perf_counter()
        emb.embed_queries(["Hvordan håndterer dere forsinkelser i prosjektet?"])
        one_ms = (time.perf_counter() - t0) * 1000
        msg = f"{name} lastet på {time.perf_counter() - started:.1f}s, ett spørsmål ≈ {one_ms:.0f} ms"
        log.info(msg)
        return emb, msg
    except Exception as exc:
        log.exception("Embedding-modellen kunne ikke lastes")
        return None, f"Embedding-modellen kunne ikke lastes ({type(exc).__name__}). Kun ordsøk."


class QueryCache:
    """Liten LRU for spørringer; samme delsetning søkes ofte flere ganger."""

    def __init__(self, size: int = 256) -> None:
        self._size = size
        self._data: OrderedDict[str, np.ndarray] = OrderedDict()

    def get(self, key: str) -> np.ndarray | None:
        val = self._data.get(key)
        if val is not None:
            self._data.move_to_end(key)
        return val

    def put(self, key: str, val: np.ndarray) -> None:
        self._data[key] = val
        self._data.move_to_end(key)
        while len(self._data) > self._size:
            self._data.popitem(last=False)
