"""Hybridsøk i minnet: tette vektorer (cosinus) + BM25 med norsk stemming.

Alt ligger i NumPy-tabeller i prosessen. For en fagbase på noen tusen til
noen titusen tekstbiter tar et søk 1–5 ms, uten nettverksrunde.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
import snowballstemmer

_WORD = re.compile(r"[0-9A-Za-zÆØÅæøåÉéÈèÜüÖöÄä]+")
_STEMMER = snowballstemmer.stemmer("norwegian")
_STEM_CACHE: dict[str, str] = {}

STOPWORDS = frozenset(
    """og i jeg det at en et den til er som på de med han av ikke der så var meg seg men ett har om vi min
    mitt ha hadde hun nå over da ved fra du ut sin dem oss opp man kan hans hvor eller hva skal selv sjøl her
    alle vil bli ble blitt kunne inn når være kom noen noe ville dere deres kun ja etter ned skulle denne for
    deg si sine sitt mot å meget hvorfor dette disse uten hvordan ingen din ditt blir samme hvilken hvilke
    sånn inni mellom vår hver hvem vors hvis både bare enn fordi før mange også slik vært være båe begge
    siden dykk dykkar dei deira deires deim di då eg ein eit eitt elles honom hjå ho hoe henne hennar hennes
    hoss hossen ikkje ingi inkje korleis korso kva kvar kvarhelst kven kvi kvifor me medan mi mine mykje no
    nokon noka nokor noko nokre si sia sidan so somt somme um upp vere vore verte vort varte vart the of and
    to in is for on that this with are be as it or an by from at
    """.split()
)


def tokenize(text: str) -> list[str]:
    out = []
    for raw in _WORD.findall(text.lower()):
        if raw in STOPWORDS or len(raw) < 2:
            continue
        stem = _STEM_CACHE.get(raw)
        if stem is None:
            stem = _STEMMER.stemWord(raw)
            if len(_STEM_CACHE) < 400_000:
                _STEM_CACHE[raw] = stem
        out.append(stem)
    return out


@dataclass
class ChunkRec:
    id: int
    doc_id: int
    title: str
    text: str
    emb: np.ndarray | None = None


@dataclass
class Hit:
    chunk: ChunkRec
    score: float
    dense: float | None
    bm25: float


class HybridIndex:
    K1 = 1.4
    B = 0.75

    def __init__(self) -> None:
        self.chunks: list[ChunkRec] = []
        self._counts: dict[int, Counter] = {}
        self._postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._idf: dict[str, float] = {}
        self._lens = np.zeros(0, dtype=np.float32)
        self._avg_len = 1.0
        self._emb = np.zeros((0, 0), dtype=np.float32)
        self._emb_rows = np.zeros(0, dtype=np.int64)

    # ------------------------------------------------------------------ bygging
    def rebuild(self, chunks: list[ChunkRec]) -> None:
        self.chunks = list(chunks)
        keep = {c.id for c in self.chunks}
        for cid in [k for k in self._counts if k not in keep]:
            del self._counts[cid]
        lens = np.zeros(len(self.chunks), dtype=np.float32)
        post: dict[str, tuple[list[int], list[int]]] = {}
        for row, chunk in enumerate(self.chunks):
            counts = self._counts.get(chunk.id)
            if counts is None:
                counts = Counter(tokenize(f"{chunk.title} {chunk.text}"))
                self._counts[chunk.id] = counts
            lens[row] = sum(counts.values())
            for term, tf in counts.items():
                rows, tfs = post.setdefault(term, ([], []))
                rows.append(row)
                tfs.append(tf)
        n = max(1, len(self.chunks))
        self._postings = {
            t: (np.asarray(r, dtype=np.int64), np.asarray(f, dtype=np.float32)) for t, (r, f) in post.items()
        }
        self._idf = {
            t: math.log(1.0 + (n - len(r) + 0.5) / (len(r) + 0.5)) for t, (r, _f) in self._postings.items()
        }
        self._lens = lens
        self._avg_len = float(lens.mean()) if len(lens) else 1.0
        with_emb = [(row, c.emb) for row, c in enumerate(self.chunks) if c.emb is not None]
        if with_emb:
            dim = with_emb[0][1].shape[0]
            with_emb = [(r, e) for r, e in with_emb if e.shape[0] == dim]
            self._emb = np.stack([e for _r, e in with_emb]).astype(np.float32)
            self._emb_rows = np.asarray([r for r, _e in with_emb], dtype=np.int64)
        else:
            self._emb = np.zeros((0, 0), dtype=np.float32)
            self._emb_rows = np.zeros(0, dtype=np.int64)

    @property
    def size(self) -> int:
        return len(self.chunks)

    @property
    def embedded(self) -> int:
        return int(len(self._emb_rows))

    # --------------------------------------------------------------------- søk
    def _bm25(self, query: str) -> np.ndarray:
        scores = np.zeros(len(self.chunks), dtype=np.float32)
        if not len(self.chunks):
            return scores
        for term in set(tokenize(query)):
            posting = self._postings.get(term)
            if posting is None:
                continue
            rows, tfs = posting
            norm = self.K1 * (1.0 - self.B + self.B * self._lens[rows] / self._avg_len)
            scores[rows] += self._idf[term] * (tfs * (self.K1 + 1.0)) / (tfs + norm)
        return scores

    def search(self, query: str, query_emb: np.ndarray | None, k: int = 4, pool: int = 24) -> list[Hit]:
        n = len(self.chunks)
        if n == 0:
            return []
        bm25 = self._bm25(query)
        fused: dict[int, float] = {}
        dense_by_row: dict[int, float] = {}

        lex_n = min(pool, n)
        lex_rows = np.argpartition(-bm25, lex_n - 1)[:lex_n]
        lex_rows = lex_rows[np.argsort(-bm25[lex_rows])]
        for rank, row in enumerate(lex_rows):
            if bm25[row] <= 0:
                break
            fused[int(row)] = fused.get(int(row), 0.0) + 1.0 / (60 + rank)

        if query_emb is not None and len(self._emb_rows) and self._emb.shape[1] == query_emb.shape[0]:
            sims = self._emb @ query_emb
            dn = min(pool, len(sims))
            top = np.argpartition(-sims, dn - 1)[:dn]
            top = top[np.argsort(-sims[top])]
            for rank, pos in enumerate(top):
                row = int(self._emb_rows[pos])
                dense_by_row[row] = float(sims[pos])
                # tett søk veier tyngst: det fanger omformuleringer, som er
                # det vanlige når et spørsmål stilles muntlig
                fused[row] = fused.get(row, 0.0) + 1.6 / (60 + rank)

        ranked = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        return [
            Hit(self.chunks[row], score, dense_by_row.get(row), float(bm25[row]))
            for row, score in ranked
        ]

    # ------------------------------------------------------- fagtermer til STT
    def key_terms(self, limit: int = 120) -> list[str]:
        """Egennavn, forkortelser og fagord som går igjen i fagbasen.

        Sendes som kontekst til talegjenkjenningen så den treffer bedre på
        ord den ellers ville bommet på.
        """
        counts: Counter = Counter()
        first_form: dict[str, str] = {}
        pattern = re.compile(r"(?<![.!?]\s)(?<!^)\b([A-ZÆØÅ][\w\-]{2,}(?:\s[A-ZÆØÅ][\w\-]{2,}){0,2}|[A-ZÆØÅ]{2,6})\b")
        for chunk in self.chunks[:4000]:
            for match in pattern.findall(chunk.text):
                key = match.lower()
                if key in STOPWORDS:
                    continue
                counts[key] += 1
                first_form.setdefault(key, match)
        terms = [first_form[k] for k, c in counts.most_common(limit * 2) if c >= 2]
        return terms[:limit]
