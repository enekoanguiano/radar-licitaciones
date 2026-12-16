"""Perfil del cliente: qué tipo de consultoría recibe el radar y qué le interesa.

Por defecto, una consultoría tecnológica de datos, software e IA. Cada despliegue puede
sustituirlo por un fichero TOML (`PROFILE_PATH`) sin tocar el código; los campos omitidos
conservan el valor por defecto. Ver `profile.example.toml`.

Las palabras clave son expresiones regulares que se comparan con el texto en minúsculas
y SIN tildes ("analitica", no "analítica"). Las configura el operador, no datos externos.
"""

from __future__ import annotations

import re
import tomllib
import unicodedata
from functools import cached_property
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

DEFAULT_DESCRIPTION = """\
una consultoría tecnológica que vende proyectos de datos, software e inteligencia
artificial: desarrollo de software a medida (aplicaciones web y móviles, plataformas,
integraciones), analítica y business intelligence (cuadros de mando, Power BI, Qlik),
ingeniería de datos (ETL, data lake, data warehouse), gobierno y calidad del dato,
ciencia de datos, machine learning e IA (modelos predictivos, IA generativa, LLMs,
chatbots), datos abiertos y sistemas de información geográfica."""

DEFAULT_KEYWORDS: tuple[str, ...] = (
    # --- datos ---
    r"analitica (de datos|avanzada|predictiva|web)",
    r"business intelligence|inteligencia de negocio|\bbi\b",
    r"cuadros? de mandos?|dashboards?",
    r"power ?bi|\bqlik|tableau",
    r"big data|ciencia de datos|data science|cientificos? de datos",
    r"ingenieria de datos|data engineering",
    r"(gobierno|gobernanza|calidad|gestion|explotacion|integracion|analisis|visualizacion"
    r"|modelado|modelizacion|mineria) (de |del )(los )?datos?\b",
    r"datos abiertos|open data|espacios? de datos|oficina del dato|plataforma de datos",
    r"data ?lake|data ?warehouse|almacen de datos|lago de datos|\betl\b|data ?mesh",
    r"sistemas? de informacion geografica|\bgis\b|\bsig\b",
    r"servicios? estadisticos?|explotacion estadistica|estudios? estadisticos?",
    # --- IA ---
    r"inteligencia artificial|\bia\b|\bai\b|machine learning|aprendizaje automatico",
    r"deep learning|modelos? predictivos?|\bllms?\b|ia generativa|chatbots?|asistente virtual",
    r"procesamiento del lenguaje natural|vision artificial|automatizacion inteligente|\brpa\b",
    r"gemelos? digital(es)?|digital twin",
    # --- software ---
    r"software",
    r"desarrollo (de )?(aplicaciones|software|portales?)",
    r"aplicaci[oó]n(es)? (movil|web|informatic)",
    r"plataforma (digital|tecnologic|web)",
    r"sistemas? de informacion|sistemas? informatic",
    r"portal web|sitio web|pagina web|\bapps?\b",
    r"mantenimiento evolutivo|desarrollo informatico|servicios informaticos",
)
# Solo cuentan si el texto tiene además contexto tecnológico: "sistema de gestión de
# residuos" no; "sistema de gestión de expedientes electrónicos" sí.
DEFAULT_AMBIGUOUS: tuple[str, ...] = (
    r"desarrollo (de )?(plataforma|sistema|soluci|herramienta)",
    r"plataforma de gestion",
    r"sistemas? de gestion",
    r"observatorio",
    r"indicadores",
    r"estadistic",
    r"encuestas?",
    r"transformacion digital",
)
DEFAULT_CONTEXT: tuple[str, ...] = (
    r"\bdatos?\b",
    r"informatic",
    r"digital",
    r"electronic",
    r"\bweb\b",
    r"\bnube\b|cloud",
    r"tecnologic",
    r"telematic",
    r"online|en linea",
    r"documental",
    r"expedientes?",
    r"analisis",
    r"explotacion",
)
# Prefijos CPV (de 8 dígitos). El 48 (paquetes de software = licencias) se excluye a
# propósito: es reventa, no un proyecto, y el Evaluator lo puntuaba 3-6.
DEFAULT_CPV_PREFIXES: tuple[str, ...] = (
    "72",  # servicios de TI: consultoría, desarrollo, datos, internet y apoyo
    "7931",  # estudios de mercado, encuestas e investigación social
    "7933",  # servicios estadísticos
    "732",  # consultoría de investigación y desarrollo
)
DEFAULT_QUERIES: tuple[str, ...] = (
    "licitación servicios análisis de datos business intelligence",
    "licitación servicios inteligencia artificial administración pública",
    "licitación desarrollo de software a medida plataforma",
    "contrato gobernanza del dato calidad de datos sector público",
)
# La búsqueda web se limita a portales de contratación: sin esto llegan ofertas de
# empleo, redes sociales y noticias que solo comparten palabras con una licitación.
DEFAULT_DOMAINS: tuple[str, ...] = (
    "contrataciondelestado.es",
    "boe.es",
    "ted.europa.eu",
    "contratacion.euskadi.eus",
    "contractaciopublica.cat",
    "contratos-publicos.comunidad.madrid",
    "juntadeandalucia.es",
    "contratosdegalicia.gal",
    "portalcontratacion.navarra.es",
)

_CPV_RE = re.compile(r"^\d{1,7}$")
_DOMAIN_RE = re.compile(r"^(?!-)[a-z0-9-]{1,63}(\.[a-z0-9-]{1,63})+$")


class ProfileError(ValueError):
    """Perfil inválido o ilegible."""


def fold(text: str) -> str:
    """Minúsculas y sin tildes, igual que el texto con el que se comparan los patrones."""
    nfkd = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def _alternation(patterns: tuple[str, ...]) -> re.Pattern[str] | None:
    if not patterns:
        return None
    return re.compile("|".join(f"(?:{p})" for p in patterns))


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    nombre: str = Field(default="consultoría de datos, software e IA", min_length=1, max_length=80)
    descripcion: str = Field(default=DEFAULT_DESCRIPTION, min_length=20, max_length=2000)
    palabras_clave: tuple[str, ...] = Field(default=DEFAULT_KEYWORDS, max_length=100)
    palabras_ambiguas: tuple[str, ...] = Field(default=DEFAULT_AMBIGUOUS, max_length=100)
    contexto: tuple[str, ...] = Field(default=DEFAULT_CONTEXT, max_length=100)
    cpv_prefijos: tuple[str, ...] = Field(default=DEFAULT_CPV_PREFIXES, max_length=100)
    consultas: tuple[str, ...] = Field(default=DEFAULT_QUERIES, min_length=1, max_length=4)
    dominios: tuple[str, ...] = Field(default=DEFAULT_DOMAINS, max_length=50)

    @field_validator("palabras_clave", "palabras_ambiguas", "contexto")
    @classmethod
    def _check_patterns(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        for p in v:
            if not p.strip() or len(p) > 300:
                raise ValueError("patrón vacío o de más de 300 caracteres")
            try:
                re.compile(p)
            except re.error as exc:
                raise ValueError(f"expresión regular inválida: {p!r} ({exc.msg})") from None
        return v

    @field_validator("cpv_prefijos")
    @classmethod
    def _check_cpv(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        for p in v:
            if not _CPV_RE.fullmatch(p):
                raise ValueError(f"prefijo CPV inválido (1-7 dígitos): {p!r}")
        return v

    @field_validator("consultas")
    @classmethod
    def _check_queries(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        if any(not q.strip() or len(q) > 400 for q in v):
            raise ValueError("cada consulta debe tener entre 1 y 400 caracteres")
        return v

    @field_validator("dominios")
    @classmethod
    def _check_domains(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        for d in v:
            if not _DOMAIN_RE.fullmatch(d):
                raise ValueError(f"dominio inválido (sin https:// ni rutas): {d!r}")
        return v

    @cached_property
    def keyword_regex(self) -> re.Pattern[str] | None:
        patterns = self.palabras_clave
        if self.cpv_prefijos:
            # Códigos de 8 dígitos tras la palabra "CPV" ("CPV: 45233223, 72000000-6"),
            # para no confundir un importe de 8 cifras con un CPV.
            prefixes = "|".join(self.cpv_prefijos)
            patterns = (
                *patterns,
                rf"\bcpv\b[\s:]*(?:\d{{8}}(?:-\d)?[\s,;]*)*?\b(?=\d{{8}}\b)(?:{prefixes})",
            )
        return _alternation(patterns)

    @cached_property
    def ambiguous_regex(self) -> re.Pattern[str] | None:
        return _alternation(self.palabras_ambiguas)

    @cached_property
    def context_regex(self) -> re.Pattern[str] | None:
        return _alternation(self.contexto)

    def matches(self, text: str) -> bool:
        """Prefiltro determinista: ¿puede interesar a este cliente?"""
        folded = fold(text)
        if self.keyword_regex is not None and self.keyword_regex.search(folded):
            return True
        return bool(
            self.ambiguous_regex is not None
            and self.context_regex is not None
            and self.ambiguous_regex.search(folded)
            and self.context_regex.search(folded)
        )


DEFAULT_PROFILE = Profile()


def load_profile(path: Path | None) -> Profile:
    """Perfil por defecto, o el del fichero TOML indicado."""
    if path is None:
        return DEFAULT_PROFILE
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ProfileError(f"no se puede leer el perfil {path}: {exc.strerror}") from None
    except tomllib.TOMLDecodeError as exc:
        raise ProfileError(f"TOML inválido en {path}: {exc}") from None
    try:
        return Profile.model_validate(data)
    except ValidationError as exc:
        msgs = "; ".join(
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}"
            for e in exc.errors(include_input=False, include_url=False)
        )
        raise ProfileError(f"perfil inválido en {path}: {msgs}") from None
