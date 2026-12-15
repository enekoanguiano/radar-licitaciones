# 📡 Radar de Licitaciones

Pipeline multi-agente (Python 3.11+, [pydantic-ai](https://ai.pydantic.dev)) que cada día
laborable busca licitaciones públicas de **desarrollo de software e IA**, las evalúa con un
LLM y envía un resumen ejecutivo a **Telegram**.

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

## Diseño

| Componente | Responsabilidad | LLM decide | Código garantiza |
|---|---|---|---|
| ScoutAgent | Recolectar candidatos | Qué consultas lanzar | Feeds oficiales siempre leídos, máx. 4 búsquedas, prefiltro, dedup, límite |
| EvaluatorAgent | Puntuar encaje | Extracción y puntuación | Esquema estricto, score 1-10, `es_relevante=false ⇒ score ≤ 3`, fechas ISO |
| BriefingAgent | Redactar y enviar | Prosa en texto plano | Formato, escapado, enlaces (desde la BD), un único envío |

El LLM **nunca produce URLs ni Markdown**: los candidatos se recogen de las APIs en las
tools y el MarkdownV2 se genera de forma determinista. Si un agente falla, el pipeline
degrada a un comportamiento determinista (búsquedas por defecto / resumen sin prosa).

### Estado de cada URL (`data/seen_urls.db`)

```
pending ──► evaluated ──► notified
   │  (3 fallos)
   └──────► failed
```

Una URL solo deja de procesarse al llegar a un estado terminal; si Telegram falla, las
seleccionadas vuelven a `pending`. Las filas terminales se purgan a los 180 días.
Los lunes la ventana es de 72 h para cubrir el fin de semana.

## Puesta en marcha local

```bash
python -m venv .venv
.venv/Scripts/pip install -e ".[dev]"      # Linux/macOS: .venv/bin/pip
cp .env.example .env                       # rellena las claves
python -m radar --dry-run                  # no envía nada ni escribe la BD; imprime el resumen
python -m radar                            # ejecución real
```

Opciones: `--dry-run`, `--max N` (máximo de licitaciones a evaluar), `-v`.
Códigos de salida: `0` ok · `1` fallo de ejecución · `2` configuración inválida.

## Configuración

Ver [`.env.example`](.env.example). Obligatorias: `TAVILY_API_KEY`, `TELEGRAM_BOT_TOKEN`,
`TELEGRAM_CHAT_ID` y la clave del proveedor de `LLM_MODEL` (`anthropic:…` →
`ANTHROPIC_API_KEY`, `openai:…` → `OPENAI_API_KEY`). `JINA_API_KEY` es opcional.

### GitHub Actions

1. *Settings → Secrets and variables → Actions → Secrets*: `ANTHROPIC_API_KEY` (u
   `OPENAI_API_KEY`), `TAVILY_API_KEY`, `JINA_API_KEY` (opcional), `TELEGRAM_BOT_TOKEN`,
   `TELEGRAM_CHAT_ID`.
2. *Variables* (opcional): `LLM_MODEL`.
3. *Settings → Actions → General → Workflow permissions*: **Read and write**.
4. Prueba manual: *Actions → Daily Radar → Run workflow* con `dry_run` marcado.

## Seguridad

- Secretos solo por entorno (`SecretStr`), redactados en logs; los logs de `httpx` están
  silenciados porque el token de Telegram viaja en la URL.
- Anti-SSRF antes de Jina: solo `https`, sin credenciales ni IPs literales, y el host debe
  resolver únicamente a IPs públicas.
- Anti prompt-injection: texto externo saneado (caracteres invisibles/control), truncado y
  delimitado; el Evaluator no tiene tools; el Briefing solo puede enviar texto escapado con
  enlaces procedentes de la BD.
- Timeouts, reintentos con backoff + `Retry-After` en 429/5xx, límite de tamaño de
  respuesta, concurrencia acotada y `UsageLimits` en cada agente.

## Tests

```bash
pytest --cov=radar            # sin red: respx mockea HTTP y TestModel/FunctionModel el LLM
ruff check src tests && mypy src
```
