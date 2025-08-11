import types
import pandas as pd
import pytest
import src.dashboard.pages.summary as summary_mod


@pytest.fixture(autouse=True)
def fake_environment(monkeypatch):
    """
    Fixture que se aplica automáticamente a todos los tests de este archivo.
    Reemplaza dependencias externas para que el test sea determinista y no toque
    archivos reales, vectorstores ni LLMs.
    """

    # 1) "get_file_path" retorna una ruta ficticia. Evitamos depender del FS real.
    monkeypatch.setattr(summary_mod, "get_file_path", lambda name: f"/tmp/{name}")

    # 2) Construimos un "pipeline" falso con los atributos mínimos que usa summary.py
    class FakeExtractor:
        # Hash estable para que el cache path sea predecible
        def _file_hash(self, path): 
            return "deadbeefcafe"

    fake_pipeline = types.SimpleNamespace(
        extractor=FakeExtractor(),
        # El comparator devuelve DataFrames vacíos (no son el foco del test)
        comparator=types.SimpleNamespace(
            compare=lambda sections_by_doc: pd.DataFrame(),
            compare_numeric=lambda sections_by_doc: pd.DataFrame()
        ),
        # "run" simula el resultado del pipeline real
        run=lambda missing: {
            "sections": {
                # Un documento con dos secciones sin hallazgos
                "doc1.pdf": {
                    "garantías": "Texto correcto sin problemas.",
                    "plazos": "Texto correcto sin problemas."
                }
            },
            "alerts": {
                # Sin hallazgos -> esperamos que en la columna "Alertas" salga "OK"
                "doc1.pdf": {
                    "garantías": [],
                    "plazos": []
                }
            },
            "ruc_check": {
                # RUC válido para validar el rendering de la fila RUC
                "doc1.pdf": {"ruc": "1234567890123", "ok": True, "reason": ""}
            }
        }
    )

    # 3) Inyectamos el pipeline falso en el módulo probado
    monkeypatch.setattr(summary_mod, "pipeline", fake_pipeline)
    # Nota: no necesitamos tocar list_uploaded_pdfs para este test


def test_analyze_documents_ok_and_severity_column():
    """
    Test de aceptación (integración mínima) para verify + summary:
    - Llama a analyze_documents con un documento simulado.
    - Verifica que "Alertas" muestre "OK" cuando no hay hallazgos.
    - Verifica que exista una columna agregada de severidad (Semáforo/Severidad).
    - Verifica que la fila RUC exista y tenga severidad neutra (⚪ ...).
    """
    # Ejecuta el flujo de análisis sobre un doc ficticio
    resumen, sec1, sec2, sec3, al1, al2, al3, comp, numc = summary_mod.analyze_documents(["doc1.pdf"])

    # Solo validamos la primera tabla de alertas (al1)
    assert isinstance(al1, pd.DataFrame)
    assert "Sección" in al1.columns
    assert "Alertas" in al1.columns

    # Según tu implementación final, la columna agregada puede llamarse "Severidad" o "Semáforo"
    sev_col = "Severidad" if "Severidad" in al1.columns else ("Semáforo" if "Semáforo" in al1.columns else None)
    assert sev_col is not None, "Falta columna agregada de severidad ('Severidad' o 'Semáforo')"

    # Las filas que corresponden a secciones sin hallazgos deben mostrar "OK" en "Alertas"
    rows = al1[al1["Sección"].isin(["garantías", "plazos"])]
    assert set(rows["Alertas"].tolist()) == {"OK"}

    # La fila RUC debe estar presente, contener el número y mostrar severidad neutra (⚪ ...)
    ruc_row = al1[al1["Sección"] == "RUC"].iloc[0]
    assert "1234567890123" in ruc_row["Alertas"]
    # Si además agregas etiqueta, típicamente sería "⚪ nula". Aquí comprobamos el prefijo ⚪.
    assert str(ruc_row[sev_col]).strip().startswith("⚪")
