import os
import sys
import json
import pandas as pd
import gradio as gr
from typing import List, Dict

# Asegurar imports relativos al proyecto
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.config import OPENAI_API_KEY
from src.pipelines.rag_pipeline import RAGGraphPipeline
from src.dashboard.pages.library import list_uploaded_pdfs, get_file_path, UPLOADS_DIR, unique_destination_path, shutil

# Inicializamos el pipeline usando OpenAI (puedes pasar allowed_types si quieres reglas duras)
pipeline = RAGGraphPipeline(openai_api_key=OPENAI_API_KEY)

# Carpeta de caché de análisis (resultados de secciones/alertas/RUC por documento)
ANALYSIS_CACHE_DIR = os.path.join(PROJECT_ROOT, ".chroma", "analysis_cache")
os.makedirs(ANALYSIS_CACHE_DIR, exist_ok=True)


def _doc_id_for_path(pdf_path: str) -> str:
    """Obtiene un ID estable (md5 corto) para el archivo PDF, consistente con la indexación."""
    try:
        return pipeline.extractor._file_hash(pdf_path)
    except Exception:
        # Fallback inseguro: nombre sin extensión
        return os.path.splitext(os.path.basename(pdf_path))[0]


def _cache_path(doc_id: str) -> str:
    return os.path.join(ANALYSIS_CACHE_DIR, f"{doc_id}.json")


def _load_doc_cache(doc_id: str) -> Dict | None:
    fp = _cache_path(doc_id)
    if not os.path.exists(fp):
        return None
    try:
        with open(fp, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _save_doc_cache(doc_id: str, payload: Dict) -> None:
    fp = _cache_path(doc_id)
    try:
        with open(fp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
    except Exception as e:
        print(f"[analysis_cache] Advertencia: no se pudo escribir caché {fp}: {e}")

_SEV_ORDER = {"baja": 1, "media": 2, "alta": 3}

def _sev_norm(x):
    return (str(x) or "").strip().lower()

def _sev_to_light(s):
    s = _sev_norm(s)
    if s == "alta":  return "🔴"
    if s == "media": return "🟠"
    if s == "baja":  return "🟢"
    return "⚪"

def _sev_to_label(s):
    s = _sev_norm(s)
    if s in ("alta", "media", "baja"):
        return s
    return "nula"

def _aggregate_severity(items):
    """
    items: lista[dict] con clave 'severidad' (puede venir None/[]).
    Devuelve: (emoji_agg, label_agg, counts_dict)
    """
    counts = {"baja": 0, "media": 0, "alta": 0}
    if not items:
        return "⚪", "nula", counts
    max_score = 0
    for it in items:
        if isinstance(it, dict):
            sev = _sev_norm(it.get("severidad", ""))
            if sev in counts:
                counts[sev] += 1
                max_score = max(max_score, _SEV_ORDER[sev])
    inv = {v: k for k, v in _SEV_ORDER.items()}
    agg_label = inv.get(max_score, "nula")
    agg_emoji = _sev_to_light(agg_label)
    return agg_emoji, agg_label, counts


# --- formateador de alertas (acepta lista[str] o lista[dict]) ---
# --- formateador de alertas (acepta lista[str] o lista[dict]) ---
def _format_alert_items(items, *, bullet=True, extra_blank_line=True, include_header=False) -> str:
    """
    items puede ser:
      - None / []                       -> "OK"
      - lista[str]
      - lista[dict] con claves: tipo, descripcion, evidencia, recomendacion, severidad

    include_header=True añade una línea resumen al inicio con el semáforo agregado
    y el conteo por severidades.
    """
    if not items:
        return "OK"

    lines = []
    prefix = "• " if bullet else ""

    if include_header:
        agg_emoji, agg_label, counts = _aggregate_severity(items)
        lines.append(f"{agg_emoji} {agg_label} — alta:{counts['alta']} | media:{counts['media']} | baja:{counts['baja']}")

    for it in items:
        if isinstance(it, str):
            s = it.strip()
            if s:
                lines.append(prefix + s)
            continue

        if isinstance(it, dict):
            tipo = (it.get("tipo") or "hallazgo").strip()
            desc = (it.get("descripcion") or "").strip()
            evid = (it.get("evidencia") or "").strip()
            rec  = (it.get("recomendacion") or "").strip()
            sev_raw = (it.get("severidad") or "").strip().lower()
            if sev_raw in ("alta", "media", "baja"):
                sev_emoji = _sev_to_light(sev_raw)
                sev_tag = f"{sev_emoji} [{sev_raw}] "
            else:
                sev_tag = ""

            chunk = f"{prefix}{sev_tag}{tipo}: {desc}"
            if evid:
                chunk += f"\n   Evidencia: {evid}"
            if rec:
                chunk += f"\n   Recomendación: {rec}"
            lines.append(chunk)
            continue

        s = str(it).strip()
        if s:
            lines.append(prefix + s)

    sep = "\n\n" if extra_blank_line else "\n"
    return sep.join(lines) if lines else "OK"


def analyze_documents(selected_files: List[str]):
    """Ejecuta el pipeline sobre los archivos seleccionados y construye salidas para el dashboard.

    Returns tuple:
    (
        resumen_text: str,
        sec1_df: pd.DataFrame | None,
        sec2_df: pd.DataFrame | None,
        sec3_df: pd.DataFrame | None,
        al1_df: pd.DataFrame | None,
        al2_df: pd.DataFrame | None,
        al3_df: pd.DataFrame | None,
        comparison_df: pd.DataFrame | None,
        numeric_comp_df: pd.DataFrame | None,
    )
    """
    if not selected_files:
        return "No se seleccionaron documentos para analizar.", None, None, None, None, None, None, None, None

    # Resolver rutas absolutas
    doc_paths: Dict[str, str] = {}
    for filename in selected_files:
        file_path = get_file_path(filename)
        if file_path:
            doc_paths[filename] = file_path

    if not doc_paths:
        return "No se pudieron encontrar los archivos seleccionados.", None, None, None, None, None, None, None, None

    # Intenta cargar resultados desde caché por documento
    sections_by_doc: Dict[str, Dict] = {}
    alerts_by_doc: Dict[str, Dict] = {}
    ruc_by_doc: Dict[str, Dict] = {}

    missing_doc_paths: Dict[str, str] = {}
    doc_ids: Dict[str, str] = {}
    for name, path in doc_paths.items():
        doc_id = _doc_id_for_path(path)
        doc_ids[name] = doc_id
        cached = _load_doc_cache(doc_id)
        if cached and "sections" in cached and "alerts" in cached and "ruc_check" in cached:
            sections_by_doc[name] = cached["sections"]
            alerts_by_doc[name] = cached["alerts"]
            ruc_by_doc[name] = cached["ruc_check"]
        else:
            missing_doc_paths[name] = path

    # Ejecuta pipeline solo para los documentos faltantes y guarda en caché
    if missing_doc_paths:
        new_results = pipeline.run(missing_doc_paths)
        for name in missing_doc_paths.keys():
            sec = new_results.get("sections", {}).get(name, {})
            alr = new_results.get("alerts", {}).get(name, {})
            rck = new_results.get("ruc_check", {}).get(name, {})
            sections_by_doc[name] = sec
            alerts_by_doc[name] = alr
            ruc_by_doc[name] = rck
            # Persistir caché
            _save_doc_cache(doc_ids[name], {
                "sections": sec,
                "alerts": alr,
                "ruc_check": rck,
            })

    # Construir comparación a partir de secciones combinadas
    try:
        comparison_table = pipeline.comparator.compare(sections_by_doc)
        numeric_comparison = pipeline.comparator.compare_numeric(sections_by_doc)
    except Exception:
        comparison_table = None
        numeric_comparison = None

    section_tables, alert_tables = [], []
    names = list(sections_by_doc.keys())

    # Observaciones RUC
    ruc_check = ruc_by_doc or {}

    for i in range(3):
        if i < len(names):
            nm = names[i]
            sec_df = pd.DataFrame(
                sections_by_doc.get(nm, {}).items(),
                columns=["Sección", "Contenido"]
            )

            al_rows = []
            for k, v in (alerts_by_doc.get(nm, {}) or {}).items():
                light, label, _ = _aggregate_severity(v)
                formatted = _format_alert_items(v, include_header=False)
                al_rows.append({"Sección": k, "Severidad": f"{light} {label}", "Alertas": formatted})
            al_df = pd.DataFrame(al_rows, columns=["Sección", "Severidad", "Alertas"])

            # Agregar fila RUC a la tabla de alertas
            rc = ruc_check.get(nm, {}) or {}
            ruc = rc.get("ruc", "")
            ok = rc.get("ok", False)
            reason = rc.get("reason") or ""
            if ruc:
                text = f"{ruc} ✅" if ok else f"{ruc} ❌ {reason}"
            else:
                text = "No detectado en el documento"
            al_df.loc[len(al_df)] = {"Sección": "RUC", "Severidad": "⚪ nula", "Alertas": text}
        else:
            sec_df = pd.DataFrame(columns=["Sección", "Contenido"])
            al_df = pd.DataFrame(columns=["Sección", "Severidad", "Alertas"])

        section_tables.append(sec_df)
        alert_tables.append(al_df)

    # Texto resumen (observación de RUC por documento)
    obs_lines = []
    for nm in names:
        rc = ruc_check.get(nm, {}) or {}
        ruc = rc.get("ruc", "")
        ok = rc.get("ok", False)
        reason = rc.get("reason") or ""
        if ruc:
            if ok:
                obs_lines.append(f"{nm}: RUC {ruc} ✅ compatible con el objeto del contrato.")
            else:
                obs_lines.append(f"{nm}: RUC {ruc} ❌ no compatible. Motivo: {reason}")
        else:
            obs_lines.append(f"{nm}: No se detectó RUC en el documento.")
    resumen_text = " | ".join(obs_lines) if obs_lines else "Sin observaciones de RUC."

    # Garantiza siempre 3 dataframes de salida
    def _safe(df_list, idx):
        return df_list[idx] if idx < len(df_list) else pd.DataFrame()

    return (
        f"Procesados: {', '.join(names)}. {resumen_text}",
        _safe(section_tables, 0), _safe(section_tables, 1), _safe(section_tables, 2),
        _safe(alert_tables, 0),   _safe(alert_tables, 1),   _safe(alert_tables, 2),
        comparison_table,
        numeric_comparison,
    )


def handle_upload_and_analyze(new_file_path):
    """Maneja la subida del archivo y lo analiza automáticamente."""
    if not new_file_path:
        # Sin cambios - mantener el estado actual
        files = list_uploaded_pdfs()
        return (
            gr.update(value=files),  # pdf_table
            gr.update(value=None),   # uploader
            gr.update(),             # resumen
            gr.update(),             # sec1
            gr.update(),             # sec2
            gr.update(),             # sec3
            gr.update(),             # al1
            gr.update(),             # al2
            gr.update(),             # al3
            gr.update(),             # comp
            gr.update()              # numc
        )

    # Manejar diferentes tipos de entrada de Gradio
    if isinstance(new_file_path, list) and len(new_file_path) > 0:
        new_file_path = new_file_path[0]

    if hasattr(new_file_path, 'name'):
        new_file_path = new_file_path.name

    if not str(new_file_path).lower().endswith(".pdf"):
        raise gr.Error("Solo se permiten archivos PDF")

    # Copiar al repositorio de uploads con nombre único
    dest_path = unique_destination_path(UPLOADS_DIR, os.path.basename(new_file_path))
    shutil.copy2(new_file_path, dest_path)

    # Actualizar la lista de archivos
    files = list_uploaded_pdfs()

    # Analizar inmediatamente el archivo subido
    filename = os.path.basename(dest_path)
    analysis_result = analyze_documents([filename])

    # Retornar: actualizar tabla + limpiar campo de subida + resultados del análisis
    return (
        gr.update(value=files),  # pdf_table
        gr.update(value=None),   # uploader
        analysis_result[0],      # resumen
        analysis_result[1],      # sec1
        analysis_result[2],      # sec2
        analysis_result[3],      # sec3
        analysis_result[4],      # al1
        analysis_result[5],      # al2
        analysis_result[6],      # al3
        analysis_result[7],      # comp
        analysis_result[8]       # numc
    )
