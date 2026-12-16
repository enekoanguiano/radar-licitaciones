from __future__ import annotations

from pathlib import Path

import pytest

from radar.__main__ import main
from radar.agents.briefing import build_instructions as briefing_instructions
from radar.agents.evaluator import build_instructions as evaluator_instructions
from radar.agents.scout import build_instructions as scout_instructions
from radar.profile import DEFAULT_PROFILE, Profile, ProfileError, load_profile

# --- prefiltro del perfil por defecto -------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Servicio de análisis de datos de movilidad urbana",
        "Cuadro de mando de indicadores de gestión",
        "Implantación de Power BI en la Diputación",
        "Oficina de gobierno del dato",
        "Construcción de un data lake corporativo",
        "Portal de datos abiertos",
        "Modelo predictivo de demanda sanitaria",
        "Asistente virtual con IA generativa",
        "Desarrollo de software de gestión de citas",
        "Observatorio con explotación de datos de empleo",
        "Servicio de soporte; Tipo: Servicios; CPV: 72267000",
        "Obras; CPV: 45233223, 45222000, 72000000",
        "Estudio sociológico; CPV 79315000-5",
    ],
)
def test_default_profile_accepts(text: str) -> None:
    assert DEFAULT_PROFILE.matches(text)


@pytest.mark.parametrize(
    "text",
    [
        "Observatorio de turismo rural",
        "Sistema de gestión de residuos urbanos",
        "Suministro de licencias; CPV: 48000000",
        "Limpieza de edificios; Importe: 72000000 EUR",  # un importe no es un CPV
        "Analítica clínica para el hospital",
        "Obras de urbanización; CPV: 45233223",
    ],
)
def test_default_profile_rejects(text: str) -> None:
    assert not DEFAULT_PROFILE.matches(text)


# --- carga desde TOML ----------------------------------------------------------


def write(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "perfil.toml"
    path.write_text(content, encoding="utf-8")
    return path


def test_no_path_returns_default() -> None:
    assert load_profile(None) is DEFAULT_PROFILE


def test_toml_overrides_only_given_fields(tmp_path: Path) -> None:
    profile = load_profile(
        write(
            tmp_path,
            'nombre = "Consultoría BI"\n'
            'palabras_clave = ["cuadros? de mando", "power ?bi"]\n'
            'cpv_prefijos = ["7231"]\n',
        )
    )
    assert profile.nombre == "Consultoría BI"
    assert profile.consultas == DEFAULT_PROFILE.consultas
    assert profile.matches("Cuadro de mando municipal")
    assert profile.matches("Servicio X; CPV: 72316000")
    assert not profile.matches("Desarrollo de software a medida")
    assert not profile.matches("Servicio X; CPV: 72212000")


def test_empty_lists_disable_cpv_and_domains(tmp_path: Path) -> None:
    profile = load_profile(write(tmp_path, "cpv_prefijos = []\ndominios = []\n"))
    assert not profile.matches("Servicio X; CPV: 72000000")
    assert profile.dominios == ()


@pytest.mark.parametrize(
    ("content", "fragment"),
    [
        ('palabras_clave = ["(sin cerrar"]', "expresión regular inválida"),
        ('cpv_prefijos = ["72A"]', "prefijo CPV inválido"),
        ('dominios = ["https://boe.es/x"]', "dominio inválido"),
        ("consultas = []", "consultas"),
        ('campo_desconocido = "x"', "campo_desconocido"),
        ("nombre = ", "TOML inválido"),
    ],
)
def test_invalid_profile_is_reported(tmp_path: Path, content: str, fragment: str) -> None:
    with pytest.raises(ProfileError, match=fragment):
        load_profile(write(tmp_path, content))


def test_missing_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(ProfileError, match="no se puede leer"):
        load_profile(tmp_path / "no-existe.toml")


def test_cli_exits_2_on_invalid_profile(
    fake_env: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PROFILE_PATH", str(write(tmp_path, 'cpv_prefijos = ["x"]')))
    assert main(["--dry-run"]) == 2


# --- el perfil llega a los agentes ---------------------------------------------


def test_profile_reaches_agent_instructions() -> None:
    profile = Profile(
        nombre="Consultoría Geo",
        descripcion="una consultoría especializada en sistemas de información geográfica.",
        consultas=("licitación SIG ayuntamiento",),
    )
    assert "sistemas de información geográfica" in scout_instructions(profile)
    assert "licitación SIG ayuntamiento" in scout_instructions(profile)
    assert "sistemas de información geográfica" in evaluator_instructions(profile)
    assert "Consultoría Geo" in briefing_instructions(profile)
