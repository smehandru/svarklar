"""Prompter og tolking av modellens svar.

Formatet er linjebasert med vilje: første linje (KJERNE) er det kandidaten
trenger først, og den kan vises i det øyeblikket de første tokenene kommer.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

DEFAULT_SCENARIO = (
    "Krevende panelintervju med flere intervjuere. Kandidaten skal svare rolig, "
    "presist og troverdig, og tåle kritiske oppfølgingsspørsmål."
)

STYLES = {
    "kort": "to støttepunkter, hvert på maks 10 ord",
    "standard": "tre støttepunkter, hvert på maks 14 ord",
    "utfyllende": "tre til fire støttepunkter, hvert på maks 20 ord",
}

LANGS = {"bokmål": "norsk bokmål", "nynorsk": "nynorsk"}

SUGGEST_SYSTEM = """Du er en lynrask intervjucoach. Du følger et krevende intervju i sanntid og legger det beste svaret på skjermen foran kandidaten, slik at kandidaten kan svare med egne ord.

SITUASJON
{scenario}

REGLER
1. FAGBASEN er førstekilde. Når utdragene under «FAGBASE» er relevante, bygger du svaret på dem og setter kildenummeret i hakeparentes etter punktet, slik: [1].
2. Dekker ikke fagbasen spørsmålet, bruker du egen kunnskap og avslutter punktet med [GK]. Utdrag som ikke passer, overser du.
3. Finn aldri på tall, navn, årstall eller personlige erfaringer. Mangler du et faktum om kandidaten, skriv punktet slik at kandidaten kan fylle inn selv.
4. Vær konsistent med det kandidaten allerede har sagt i dialogen, og bygg videre på det.
5. Skriv {lang}, muntlig og direkte – slik en dyktig kandidat ville sagt det. Ingen innledning, ingen forklaring.

FORMAT – nøyaktig disse linjene og ingenting annet:
KJERNE: <én setning kandidaten kan åpne med, maks 18 ord>
• <støttepunkt>
• <støttepunkt>
UNNGÅ: <én felle å styre unna, maks 10 ord>

Bruk {style}. Linjen UNNGÅ tar du bare med når det finnes en reell felle.

Hvis det siste intervjuerne sa ikke krever noe svar fra kandidaten (småprat, praktisk informasjon, intervjuerne snakker seg imellom), svarer du bare: PASS"""

FOLLOW_SYSTEM = """Du er intervjucoach og følger med mens kandidaten svarer. Du får spørsmålet, svarforslaget kandidaten har på skjermen (nummererte linjer), utdrag fra fagbasen og det kandidaten har sagt så langt.

Kandidaten velger selv vinkel. Følger kandidaten en annen vei enn forslaget, tilpasser du rådet til kandidatens vei i stedet for å dra kandidaten tilbake.

Svar KUN med ett JSON-objekt på én linje, uten annen tekst:
{{"dekket":[numre på linjer kandidaten allerede har fått frem],"neste":"det beste kandidaten kan si nå, maks 14 ord, {lang}","obs":"kun hvis kandidaten sier noe som strider mot fagbasen eller sporer av, maks 12 ord – ellers tom","ferdig":true eller false}}

«ferdig» er true når spørsmålet er besvart og kandidaten bør runde av; da er «neste» en kort avslutningssetning."""


@dataclass
class Suggestion:
    kjerne: str = ""
    punkter: list[str] = field(default_factory=list)
    unngaa: str = ""

    def lines(self) -> list[str]:
        return ([self.kjerne] if self.kjerne else []) + self.punkter


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rsplit(" ", 1)[0] + "…"


def format_sources(hits) -> tuple[str, list[dict]]:
    if not hits:
        return "(ingen treff i fagbasen for dette spørsmålet)", []
    blocks, sources = [], []
    for n, hit in enumerate(hits, start=1):
        blocks.append(f"[{n}] {hit.chunk.title}: {_clip(hit.chunk.text, 720)}")
        sources.append({"n": n, "title": hit.chunk.title, "doc_id": hit.chunk.doc_id})
    return "\n".join(blocks), sources


def suggestion_messages(
    *, scenario: str, style: str, lang: str, hits, history: str, question: str, speaker: str, speculative: bool
) -> tuple[list[dict], list[dict]]:
    kb_text, sources = format_sources(hits)
    system = SUGGEST_SYSTEM.format(
        scenario=(scenario or DEFAULT_SCENARIO).strip()[:1500],
        lang=LANGS.get(lang, LANGS["bokmål"]),
        style=STYLES.get(style, STYLES["standard"]),
    )
    parts = [f"FAGBASE\n{kb_text}"]
    if history:
        parts.append(f"DIALOG SÅ LANGT\n{history}")
    note = " (fortsatt i gang – svar på det mest sannsynlige spørsmålet)" if speculative else ""
    parts.append(f"SISTE FRA INTERVJUERNE{note}\n{speaker}: {question.strip()}")
    parts.append("Gi svarforslaget nå.")
    return (
        [{"role": "system", "content": system}, {"role": "user", "content": "\n\n".join(parts)}],
        sources,
    )


def follow_messages(*, lang: str, question: str, suggestion: Suggestion, hits, answer: str) -> list[dict]:
    kb_text, _ = format_sources(hits[:2] if hits else [])
    numbered = "\n".join(f"{i}. {line}" for i, line in enumerate(suggestion.lines()))
    user = (
        f"SPØRSMÅL\n{_clip(question, 600)}\n\n"
        f"FORSLAG PÅ SKJERMEN\n{numbered or '(ingen)'}\n\n"
        f"FAGBASE\n{kb_text}\n\n"
        f"KANDIDATEN HAR SAGT SÅ LANGT\n«{_clip(answer, 900)}»"
    )
    return [
        {"role": "system", "content": FOLLOW_SYSTEM.format(lang=LANGS.get(lang, LANGS["bokmål"]))},
        {"role": "user", "content": user},
    ]


_BULLET = re.compile(r"^\s*(?:[•\-–*·]|\d+[.)])\s+")
_KJERNE = re.compile(r"^\s*\**\s*KJERNE\s*\**\s*:\s*", re.I)
_UNNGAA = re.compile(r"^\s*\**\s*UNNG[ÅA]\s*\**\s*:\s*", re.I)


def parse_suggestion(text: str) -> Suggestion:
    sug = Suggestion()
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if _KJERNE.match(line):
            sug.kjerne = _KJERNE.sub("", line).strip()
        elif _UNNGAA.match(line):
            sug.unngaa = _UNNGAA.sub("", line).strip()
        elif _BULLET.match(line):
            sug.punkter.append(_BULLET.sub("", line).strip())
        elif not sug.kjerne:
            sug.kjerne = line
        else:
            sug.punkter.append(line)
    return sug


def is_pass(text: str) -> bool:
    return text.strip().strip(".!*\"'«»").upper().startswith("PASS")


def parse_follow(text: str) -> dict | None:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(text[start:end + 1])
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    covered = []
    for item in obj.get("dekket") or []:
        try:
            covered.append(int(item))
        except (TypeError, ValueError):
            continue
    return {
        "covered": sorted(set(covered)),
        "next": str(obj.get("neste") or "").strip()[:200],
        "obs": str(obj.get("obs") or "").strip()[:160],
        "done": bool(obj.get("ferdig")),
    }


BENCH_MESSAGES = suggestion_messages(
    scenario=DEFAULT_SCENARIO,
    style="standard",
    lang="bokmål",
    hits=[],
    history="Intervjuer A: Velkommen. Fortell kort om deg selv.\nKandidat: Jeg har ledet tverrfaglige team i åtte år.",
    question="Du har aldri hatt budsjettansvar i denne størrelsen. Hvorfor skal vi tro at du klarer det?",
    speaker="Intervjuer B",
    speculative=False,
)[0]
