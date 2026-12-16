# 📡 Radar de Licitaciones

**[English](#english) · [Español](#español)**

---

## English

A multi-agent pipeline (Python 3.11+, [pydantic-ai](https://ai.pydantic.dev)) that runs every
weekday, finds Spanish public tenders for **data, software and AI consultancies**, scores them
against the client's profile with an LLM and sends an executive summary to **Telegram**.

```
GitHub Actions (Mon-Fri 07:00 UTC)
        │
        ▼
 ScoutAgent ──► PLACSP (Atom) + Tavily ──► keyword prefilter + dedup (seen_urls.db)
        │
        ▼
 EvaluatorAgent ──► Jina Reader ──► TenderEvaluation (strict Pydantic)
        │                                   │ puntuacion_encaje ≥ 7
        ▼                                   ▼
 BriefingAgent ──► tool send_telegram_message ──► Telegram (MarkdownV2)
        │
        ▼
 commit data/seen_urls.db
```

### Design

| Component | Responsibility | The LLM decides | The code guarantees |
|---|---|---|---|
| ScoutAgent | Collect candidates | Which searches to run | Official feeds always read, max. 4 searches, prefilter, dedup, cap |
| EvaluatorAgent | Score the fit | Extraction and scoring | Strict schema, score 1-10, `es_relevante=false ⇒ score ≤ 3`, ISO dates |
| BriefingAgent | Write and send | Plain-text prose | Formatting, escaping, links (from the DB), a single send |

The LLM **never produces URLs or Markdown**: candidates are collected from the APIs inside the
tools, and the MarkdownV2 is generated deterministically. If an agent fails, the pipeline falls
back to deterministic behaviour (default searches / summary without prose).

#### State of each URL (`data/seen_urls.db`)

```
pending ──► evaluated ──► notified
   │  (3 failures)
   └──────► failed
```

A URL stops being processed only when it reaches a terminal state; if Telegram fails, the
selected tenders go back to `pending`. Terminal rows are pruned after 180 days.
On Mondays the search window is 72 h to cover the weekend.

### Local setup

```bash
python -m venv .venv
.venv/Scripts/pip install -e ".[dev]"      # Linux/macOS: .venv/bin/pip
cp .env.example .env                       # fill in the keys
python -m radar --dry-run                  # sends nothing, writes nothing; prints the summary
python -m radar                            # real run
```

Options: `--dry-run`, `--max N` (maximum tenders to evaluate), `-v`.
Exit codes: `0` ok · `1` runtime failure · `2` invalid configuration.

### Configuration

See [`.env.example`](.env.example). Required: `TAVILY_API_KEY`, `TELEGRAM_BOT_TOKEN`,
`TELEGRAM_CHAT_ID` and the key for the `LLM_MODEL` provider (default
`google:gemini-3.5-flash-lite` → `GEMINI_API_KEY`, free tier; alternative `anthropic:…` →
`ANTHROPIC_API_KEY`). `JINA_API_KEY` is optional.

> **Windows tip:** Notepad may save the file as `.env.txt`, which the radar does not read and
> git does **not** ignore. Make sure it is named exactly `.env`.

#### Client profile

Each deployment serves one consultancy. By default the radar targets a general data, software
and AI consultancy. To tailor it, copy [`profile.example.toml`](profile.example.toml), adjust
it and set `PROFILE_PATH`: description of the services (used by the Evaluator to score),
keywords, CPV prefixes, fallback queries and the procurement portals searched on the web. Omitted
fields keep their defaults; an invalid profile stops the radar at startup (exit code 2).

#### GitHub Actions

1. *Settings → Secrets and variables → Actions → Secrets*: `GEMINI_API_KEY` (or
   `ANTHROPIC_API_KEY`), `TAVILY_API_KEY`, `JINA_API_KEY` (optional), `TELEGRAM_BOT_TOKEN`,
   `TELEGRAM_CHAT_ID`.
2. *Variables* (optional): `LLM_MODEL`, `PROFILE_PATH` (path of the profile committed to the repo).
3. *Settings → Actions → General → Workflow permissions*: **Read and write**.
4. Manual test: *Actions → Daily Radar → Run workflow* with `dry_run` checked.

### Telegram bot commands

```bash
python -m radar.bot        # or: radar-bot
```

While it is running (Ctrl+C to stop it), the bot answers in your chat to:

| Command | What it does |
|---|---|
| `/radar` | Searches now and sends the summary (2-4 min) |
| `/radar 10` | Same, evaluating at most 10 tenders (cap 50) |
| `/estado` | Search in progress, last search and database counts |
| `/ayuda` | List of commands |

- It only obeys the `TELEGRAM_CHAT_ID` chat; any other chat is ignored.
- On start-up it discards commands sent while it was off.
- On-demand searches **do not write** `data/seen_urls.db`: the state is owned by the daily
  GitHub Actions run, so there are no conflicts on `git pull`. As a result, a tender seen with
  `/radar` may show up again in the daily summary.
- Run `git pull` now and then so the bot uses the latest database.

### Security

- Secrets only via environment variables (`SecretStr`), redacted in logs; HTTP library logs are
  silenced because the Telegram token travels in the URL.
- SSRF protection before Jina: `https` only, no credentials or literal IPs, and the host must
  resolve only to public IPs.
- Prompt-injection protection: external text is sanitised (invisible/control characters),
  truncated and delimited; the Evaluator has no tools; the Briefing can only send escaped text
  with links taken from the DB.
- Timeouts (including a cap per LLM call), retries with backoff + `Retry-After` on 429/5xx,
  response size limit, bounded concurrency and `UsageLimits` on every agent.

### Tests

```bash
pytest --cov=radar            # offline: respx mocks HTTP, TestModel/FunctionModel mock the LLM
ruff check src tests && mypy src
```

---

## Español

Pipeline multi-agente (Python 3.11+, [pydantic-ai](https://ai.pydantic.dev)) que cada día
laborable busca licitaciones públicas para **consultorías de datos, software e IA**, las evalúa
con un LLM según el perfil del cliente y envía un resumen ejecutivo a **Telegram**.

```
GitHub Actions (L-V 07:00 UTC)
        │
        ▼
 ScoutAgent ──► PLACSP (Atom) + Tavily ──► prefiltro + dedup (seen_urls.db)
        │
        ▼
 EvaluatorAgent ──► Jina Reader ──► TenderEvaluation (Pydantic estricto)
        │                                   │ puntuacion_encaje ≥ 7
        ▼                                   ▼
 BriefingAgent ──► tool send_telegram_message ──► Telegram (MarkdownV2)
        │
        ▼
 commit de data/seen_urls.db
```

### Diseño

| Componente | Responsabilidad | LLM decide | Código garantiza |
|---|---|---|---|
| ScoutAgent | Recolectar candidatos | Qué consultas lanzar | Feeds oficiales siempre leídos, máx. 4 búsquedas, prefiltro, dedup, límite |
| EvaluatorAgent | Puntuar encaje | Extracción y puntuación | Esquema estricto, score 1-10, `es_relevante=false ⇒ score ≤ 3`, fechas ISO |
| BriefingAgent | Redactar y enviar | Prosa en texto plano | Formato, escapado, enlaces (desde la BD), un único envío |

El LLM **nunca produce URLs ni Markdown**: los candidatos se recogen de las APIs en las
tools y el MarkdownV2 se genera de forma determinista. Si un agente falla, el pipeline
degrada a un comportamiento determinista (búsquedas por defecto / resumen sin prosa).

#### Estado de cada URL (`data/seen_urls.db`)

```
pending ──► evaluated ──► notified
   │  (3 fallos)
   └──────► failed
```

Una URL solo deja de procesarse al llegar a un estado terminal; si Telegram falla, las
seleccionadas vuelven a `pending`. Las filas terminales se purgan a los 180 días.
Los lunes la ventana es de 72 h para cubrir el fin de semana.

### Puesta en marcha local

```bash
python -m venv .venv
.venv/Scripts/pip install -e ".[dev]"      # Linux/macOS: .venv/bin/pip
cp .env.example .env                       # rellena las claves
python -m radar --dry-run                  # no envía nada ni escribe la BD; imprime el resumen
python -m radar                            # ejecución real
```

Opciones: `--dry-run`, `--max N` (máximo de licitaciones a evaluar), `-v`.
Códigos de salida: `0` ok · `1` fallo de ejecución · `2` configuración inválida.

### Configuración

Ver [`.env.example`](.env.example). Obligatorias: `TAVILY_API_KEY`, `TELEGRAM_BOT_TOKEN`,
`TELEGRAM_CHAT_ID` y la clave del proveedor de `LLM_MODEL` (por defecto
`google:gemini-3.5-flash-lite` → `GEMINI_API_KEY`, plan gratuito; alternativa `anthropic:…` →
`ANTHROPIC_API_KEY`). `JINA_API_KEY` es opcional.

> **Cuidado en Windows:** Notepad puede guardar el archivo como `.env.txt`, que el radar
> no lee y que **no** está ignorado por git. Comprueba que se llama exactamente `.env`.

#### Perfil del cliente

Cada despliegue da servicio a una consultoría. Por defecto, el radar busca para una
consultoría generalista de datos, software e IA. Para ajustarlo, copia
[`profile.example.toml`](profile.example.toml), adáptalo y define `PROFILE_PATH`: descripción de
los servicios (con la que el Evaluator puntúa), palabras clave, prefijos CPV, consultas de
respaldo y portales de contratación donde se busca en la web. Los campos omitidos conservan su
valor por defecto; un perfil inválido detiene el radar al arrancar (código de salida 2).

#### GitHub Actions

1. *Settings → Secrets and variables → Actions → Secrets*: `GEMINI_API_KEY` (o
   `ANTHROPIC_API_KEY`), `TAVILY_API_KEY`, `JINA_API_KEY` (opcional), `TELEGRAM_BOT_TOKEN`,
   `TELEGRAM_CHAT_ID`.
2. *Variables* (opcional): `LLM_MODEL`, `PROFILE_PATH` (ruta del perfil subido al repo).
3. *Settings → Actions → General → Workflow permissions*: **Read and write**.
4. Prueba manual: *Actions → Daily Radar → Run workflow* con `dry_run` marcado.

### Bot de Telegram con comandos

```bash
python -m radar.bot        # o: radar-bot
```

Mientras está en marcha (Ctrl+C para pararlo), el bot responde en tu chat a:

| Comando | Qué hace |
|---|---|
| `/radar` | Busca ahora y envía el resumen (2-4 min) |
| `/radar 10` | Igual, evaluando como máximo 10 licitaciones (tope 50) |
| `/estado` | Búsqueda en curso, última búsqueda y recuento de la base de datos |
| `/ayuda` | Lista de comandos |

- Solo obedece al chat de `TELEGRAM_CHAT_ID`; los demás se ignoran.
- Al arrancar descarta los comandos enviados mientras estaba apagado.
- Las búsquedas bajo demanda **no escriben** `data/seen_urls.db`: el estado lo lleva la
  ejecución diaria de GitHub Actions, así no hay conflictos al hacer `git pull`. Por eso
  una licitación vista con `/radar` puede volver a salir en el resumen diario.
- Haz `git pull` de vez en cuando para que el bot use la base de datos más reciente.

### Seguridad

- Secretos solo por entorno (`SecretStr`), redactados en logs; los logs de las librerías HTTP
  están silenciados porque el token de Telegram viaja en la URL.
- Anti-SSRF antes de Jina: solo `https`, sin credenciales ni IPs literales, y el host debe
  resolver únicamente a IPs públicas.
- Anti prompt-injection: texto externo saneado (caracteres invisibles/control), truncado y
  delimitado; el Evaluator no tiene tools; el Briefing solo puede enviar texto escapado con
  enlaces procedentes de la BD.
- Timeouts (incluido un tope por llamada al LLM), reintentos con backoff + `Retry-After` en
  429/5xx, límite de tamaño de respuesta, concurrencia acotada y `UsageLimits` en cada agente.

### Tests

```bash
pytest --cov=radar            # sin red: respx mockea HTTP y TestModel/FunctionModel el LLM
ruff check src tests && mypy src
```
