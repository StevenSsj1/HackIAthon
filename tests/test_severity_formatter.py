import types
import pytest
from src.dashboard.pages.summary import _format_alert_items, _aggregate_severity


def _unpack_agg(res):
    """
    Helper para desempaquetar la salida de _aggregate_severity.

    Soporta dos variantes:
      - (emoji, counts)                     -> versión antigua
      - (emoji, label, counts)              -> versión nueva (con etiqueta agregada)
    Devuelve siempre: (emoji, counts)
    """
    if isinstance(res, tuple) and len(res) == 3:
        emoji, _label, counts = res
        return emoji, counts
    emoji, counts = res
    return emoji, counts


def test_format_returns_ok_when_empty_none():
    """
    Cuando no hay hallazgos (lista vacía o None),
    el formatter debe devolver exactamente 'OK'.
    """
    assert _format_alert_items([]) == "OK"
    assert _format_alert_items(None) == "OK"


def test_format_includes_sev_when_known_levels():
    """
    Si los ítems traen severidades válidas (alta|media|baja),
    el texto formateado debe incluir esas etiquetas.
    """
    items = [
        {"tipo": "legal", "descripcion": "X", "evidencia": "foo bar baz ...", "recomendacion": "", "severidad": "alta"},
        {"tipo": "otro",  "descripcion": "Y", "evidencia": "",                 "recomendacion": "", "severidad": "media"},
        {"tipo": "legal", "descripcion": "Z", "evidencia": "",                 "recomendacion": "", "severidad": "baja"},
    ]
    out = _format_alert_items(items)
    # Debe mencionar etiquetas conocidas si existen
    assert "[alta]"  in out
    assert "[media]" in out
    assert "[baja]"  in out


def test_format_does_not_print_nula_inside_items_when_missing_sev():
    """
    Si un ítem NO trae severidad, no debe imprimirse 'nula' dentro del texto del hallazgo.
    La etiqueta 'nula' se reserva para la columna agregada (no para el detalle).
    """
    items = [
        {"tipo": "legal", "descripcion": "Sin sev",      "evidencia": "", "recomendacion": ""},
        {"tipo": "legal", "descripcion": "Con sev alta", "evidencia": "", "recomendacion": "", "severidad": "alta"},
    ]
    out = _format_alert_items(items)
    assert "nula" not in out.lower()  # Solo en columna agregada, no en el texto
    assert "[alta]" in out            # La que sí tiene severidad válida debe aparecer


def test_aggregate_severity_counts_and_emoji():
    """
    _aggregate_severity debe contear severidades válidas y devolver el emoji agregado correcto.
    Con al menos una 'alta', el agregado debe ser 🔴.
    También debe ignorar valores desconocidos para no contaminar los conteos.
    """
    items = [
        {"severidad": "baja"},
        {"severidad": "media"},
        {"severidad": "alta"},
        {"severidad": "ALTA"},         # mayúsculas deben normalizarse
        {"severidad": "desconocida"}   # debe ignorarse en conteos
    ]
    emoji, counts = _unpack_agg(_aggregate_severity(items))

    # Revisa conteos robustos
    assert counts["baja"]  == 1
    assert counts["media"] == 1
    assert counts["alta"]  == 2

    # Con al menos un "alta", el agregado debe ser 🔴
    assert emoji == "🔴"


def test_aggregate_severity_for_none_empty():
    """
    Si no hay ítems (None), el agregado debe ser '⚪' y todos los conteos en 0.
    """
    emoji, counts = _unpack_agg(_aggregate_severity(None))
    assert emoji == "⚪"
    assert counts == {"baja": 0, "media": 0, "alta": 0}
