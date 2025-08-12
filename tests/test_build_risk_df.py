import pandas as pd
from src.agents.compare import ComparatorAgent

def test_build_risk_df_counts_and_unknowns():
    # Datos de entrada simulados para el agente:
    # Estructura: {documento: {seccion: [hallazgos...]}}
    alerts_by_doc = {
        "docA.pdf": {
            "multas": [
                {"tipo": "legal",        "severidad": "alta"},
                {"tipo": "legal",        "severidad": "media"},
                {"tipo": "ambigüedad",   "severidad": "baja"},
                {"tipo": "raro",         "severidad": "critica"},  # tipo y severidad no contemplados
            ],
            "garantías": []  # sección sin hallazgos
        },
        "docB.pdf": {
            "plazos": [
                {"tipo": "contradicción","severidad": "media"}
            ]
        }
    }

    # Instanciamos el comparador sin LLM (no se usa aquí)
    cmp = ComparatorAgent(api_key=None)

    # Ejecutamos la agregación de riesgos -> DataFrame por documento
    df = cmp.build_risk_df(alerts_by_doc)

    # Comprobamos que el DataFrame tenga las columnas esperadas
    expect_cols = {
        "documento","total_hallazgos",
        # conteo por tipo de hallazgo normalizado
        "vacio","legal","ambiguedad","contradiccion","clausula_problematica","otro",
        # conteo por severidad
        "sev_baja","sev_media","sev_alta"
    }
    assert expect_cols.issubset(set(df.columns))

    # -------- Validaciones para docA.pdf --------
    rowA = df[df["documento"] == "docA.pdf"].iloc[0]

    # Total de hallazgos: 4 (todos los de "multas"; "garantías" está vacío)
    assert rowA["total_hallazgos"] == 4

    # Tipos: 2 legales, 1 ambigüedad y 1 desconocido que debe caer en "otro"
    assert rowA["legal"] == 2
    assert rowA["ambiguedad"] == 1
    assert rowA["otro"] == 1  # el tipo "raro" se agrega a 'otro'

    # Severidades: alta=1, media=1, baja=1; "critica" se ignora en el conteo
    assert rowA["sev_alta"] == 1
    assert rowA["sev_media"] == 1
    assert rowA["sev_baja"] == 1  # 'critica' no suma a ninguna severidad conocida

    # -------- Validaciones para docB.pdf --------
    rowB = df[df["documento"] == "docB.pdf"].iloc[0]

    # Un solo hallazgo de tipo "contradicción" y severidad "media"
    assert rowB["contradiccion"] == 1
    assert rowB["sev_media"] == 1
