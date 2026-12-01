# Svarklar

Svarforslag i sanntid under krevende intervjuer, på norsk. Mobilen ligger på
bordet, hører både intervjuerne og kandidaten, og viser et forslag til svar
idet spørsmålet er stilt. Mens kandidaten svarer, følger appen med og
tilpasser rådene til det kandidaten faktisk sier.

«Svarklar» er en arbeidstittel. Navnet i grensesnittet styres av `APP_NAME`.

## Slik henger det sammen

```
mobil (nettleser)                 Railway (én prosess)                    eksterne tjenester
┌──────────────────┐  PCM16 16 kHz  ┌──────────────────────────────┐  lyd   ┌────────────────────┐
│ mikrofon          │──────────────▶│ /ws  LiveSession               │──────▶│ Soniox stt-rt-v6   │
│ AudioWorklet      │   40 ms-biter │  ├ Dialogue: replikker, roller │◀──────│ tokens + taler-ID  │
│                   │               │  ├ tidligstart / behold / lås  │        └────────────────────┘
│ svarkort          │◀──────────────│  ├ KnowledgeBase (i minnet)    │  prompt ┌────────────────────┐
│ transkript        │  JSON-meldinger│  └ LlmClient (HTTP/2, varm)    │──────▶│ LLM (OpenAI-API)   │
└──────────────────┘               │  Postgres: dokumenter, oppsett │◀──────│ strøm av tokens    │
                                    └──────────────────────────────┘        └────────────────────┘
```

* **Lyd** går fra mobilen til serveren og videre til Soniox. Serveren står
  mellom fordi transkriptet da er hos den som skal kalle språkmodellen, uten
  en ekstra runde via mobilnettet.
* **Fagbasen** er førstekilde. Dokumenter deles i biter på ca. 850 tegn,
  får en embedding (multilingual-e5-small, kjørt lokalt i prosessen) og
  søkes med en blanding av meningssøk og ordsøk (BM25 med norsk stemming).
  Søket tar noen få millisekunder og krever ingen nettverksrunde.
  Punkter som bygger på fagbasen merkes med kilde; resten merkes som
  generell kunnskap.
* **Roller.** Soniox merker hver ytring med en taler-ID. Ved start sier
  kandidaten én setning, og den ID-en blir «deg». Alle andre er intervjuere.
  Bommer talerskillet, rettes det med ett trykk på replikken i transkriptet
  eller med «Det er meg nå».
* **Alt som sies blir med videre**, også når kandidaten svarer uten å se på
  skjermen. Neste forslag bygger på det kandidaten allerede har sagt.

## Hvordan ventetiden holdes nede

Kjeden «vent til spørsmålet er ferdig → transkriber → søk → kall modellen»
kan ikke bli raskere enn summen av leddene, og det er typisk godt over et
halvt sekund. Motoren gjør derfor tre ting:

1. **Starter før spørsmålet er ferdig.** Så snart det er nok ord til å se
   hvor spørsmålet er på vei, startes et forslag. Vokser spørsmålet ut over
   det forslaget har sett, startes et nytt.
2. **Beholder det som fortsatt passer.** Når intervjueren er ferdig,
   beholdes forslaget hvis det hadde sett det meste av spørsmålet og de
   siste ordene ikke er av typen som snur meningen («men», «ikke»,
   «hvorfor» …). Da kan første linje stå på skjermen idet spørsmålet slutter.
3. **Kontrollerer i bakgrunnen.** Et beholdt forslag sammenlignes med et
   svar laget på hele spørsmålet. Sier de i praksis det samme, blir det
   stående. Hvis ikke, byttes kortet ut («justert»).

Mens kandidaten svarer, sendes svaret så langt til modellen med jevne
mellomrom. Tilbake kommer hvilke punkter som er dekket, hva som er lurt å si
nå, og et varsel hvis noe strider mot fagbasen.

### Hva som måles

For hvert spørsmål måles tiden fra siste ord i spørsmålet (tidsstempel fra
talegjenkjenningen) til første linje er sendt til mobilen, pluss målt
nettverksrunde mobil ↔ server. Tallet vises øverst i økten og i
oppsummeringen etterpå, sammen med hvor mange forslag som ble justert.

Under **Oppsett → Tilkoblinger** kan språkmodellens tid til første ord måles
fra Railway-serveren. Det tallet, sammen med Soniox sin forsinkelse, avgjør
hvor ofte første linje kommer innen 300 ms.

`python -m scripts.latency_sim` simulerer tjue spørsmål under ulike
antakelser. Det er en simulering av motorens logikk, ikke en måling av
leverandørene.

## Miljøvariabler

Se `.env.example` for alle. De som må settes:

| Variabel | Hva |
| --- | --- |
| `ACCESS_CODE` | Felles tilgangskode. Uten den er siden stengt. |
| `DATABASE_URL` | Postgres. I Railway: `${{Postgres.DATABASE_URL}}`. |
| `SONIOX_API_KEY` | Nøkkel fra console.soniox.com. |
| `LLM_API_KEY` | Nøkkel til språkmodellen. |
| `LLM_BASE_URL`, `LLM_MODEL` | Standard er Cerebras og `qwen-3.8-27b`. |

Språkmodellen kan være et hvilket som helst OpenAI-kompatibelt endepunkt.
Eksempler:

| Leverandør | `LLM_BASE_URL` | `LLM_MODEL` | Merknad |
| --- | --- | --- | --- |
| Cerebras | `https://api.cerebras.ai/v1` | `qwen-3.8-27b` | `LLM_REASONING_EFFORT=none` |
| Groq | `https://api.groq.com/openai/v1` | `qwen/qwen3.8-27b` | `LLM_REASONING_EFFORT=none` |
| Cerebras / Groq | som over | `gpt-oss-120b` / `openai/gpt-oss-120b` | kan ikke slå av resonnering; klienten faller tilbake til `low` |
| OpenAI | `https://api.openai.com/v1` | valgfri | sett `LLM_TEMPERATURE=none` for modeller som ikke tar temperatur |
| Azure OpenAI | `https://<ressurs>.openai.azure.com/openai/v1` | navnet på utrullingen | |

Klienten prøver seg frem én gang på parameternavn (`max_completion_tokens`
eller `max_tokens`, `reasoning_effort`, `temperature`) og husker hva som
virket.

For lavest ventetid fra Norge bør tjenesten ligge i Railway-regionen EU West
og Soniox-prosjektet i EU-regionen (`SONIOX_WS_URL`, egen nøkkel).

## Kjøre lokalt

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
ACCESS_CODE=test EMBED_BACKEND=hash uvicorn app.main:app --reload
```

`EMBED_BACKEND=hash` bruker en enkel stedfortreder for embedding-modellen og
er bare for utvikling. Uten nøkler virker demoen (hermet tale og hermet
språkmodell).

```bash
python -m pytest                      # enhetstester + adaptere mot lokale etterligninger + hele appen
TEST_DATABASE_URL=postgresql://… python -m pytest tests/test_pg.py
python -m scripts.simulate            # demomanuset gjennom motoren, med tidslinje
python -m scripts.latency_sim         # simulert ventetid under ulike antakelser
```

## Personvern

* Lyd lagres ikke av appen. Den sendes til Soniox for transkribering.
* Transkript og forslag ligger i minnet så lenge økten varer og lagres ikke.
* Det som lagres i Postgres er fagbasen og oppsettet.
* Alle i rommet bør vite at samtalen blir transkribert.

## Kjente begrensninger

* Talerskille i sanntid er ikke feilfritt. Like stemmer og folk som snakker i
  munnen på hverandre kan gi feil rolle. Derfor finnes rettingen med ett trykk.
* Hvis forbindelsen til Soniox må startes på nytt, begynner taler-ID-ene
  forfra, og kandidaten må pekes ut igjen.
* Skannede PDF-er uten tekstlag kan ikke leses inn.
* Én prosess, én fagbase, én tilgangskode. Bygget for intern test.
