import os, sys
from typing import List, Dict
import gradio as gr
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.dashboard.pages.library import list_uploaded_pdfs, get_file_path
from src.config import OPENAI_API_KEY
from src.pipelines.rag_pipeline import RAGGraphPipeline
from src.agents.compare_llm import CompareNarratorAgent

def _get_pdf_names() -> List[str]:
    rows = list_uploaded_pdfs()
    return [row[1] for row in rows] if rows else []

def refresh_choices():
    return gr.update(choices=_get_pdf_names())

def _empty_fig(title: str):
    fig = plt.figure()
    plt.title(title)
    plt.text(0.5, 0.5, "Sin datos suficientes", ha="center", va="center")
    plt.axis("off")
    return fig

def _bar_if_possible(x, y, title: str, xlabel: str | None = None, ylabel: str | None = None):
    try:
        fig = plt.figure()
        plt.bar(x, y)
        plt.title(title)
        if xlabel: plt.xlabel(xlabel)
        if ylabel: plt.ylabel(ylabel)
        plt.xticks(rotation=20, ha="right")
        return fig
    except Exception:
        return _empty_fig(title)

def _stacked_severity_bars(risk_df: pd.DataFrame) -> plt.Figure:
    title = "Riesgos por severidad (apilado)"
    if risk_df is None or risk_df.empty or "documento" not in risk_df.columns:
        return _empty_fig(title)
    try:
        df = risk_df.copy()

        # Asegurar columnas y tipos numéricos
        for c in ("sev_baja", "sev_media", "sev_alta"):
            df[c] = pd.to_numeric(df.get(c, 0), errors="coerce").fillna(0)

        x = df["documento"].astype(str).tolist()
        b = df["sev_baja"].to_numpy()
        m = df["sev_media"].to_numpy()
        a = df["sev_alta"].to_numpy()

        # Colores fijos por severidad (semáforo)
        color_baja  = "#2ecc71"  # verde
        color_media = "#f39c12"  # naranja
        color_alta  = "#e74c3c"  # rojo

        fig = plt.figure()
        plt.bar(x, b, label="Baja",  color=color_baja)
        plt.bar(x, m, bottom=b,   label="Media", color=color_media)
        plt.bar(x, a, bottom=b+m, label="Alta",  color=color_alta)

        plt.title(title)
        plt.ylabel("Conteo de hallazgos")
        plt.xticks(rotation=20, ha="right")
        plt.legend(title="Severidad", loc="upper right")
        plt.tight_layout()
        return fig
    except Exception:
        return _empty_fig(title)


def _build_compare_plots(numeric_df: pd.DataFrame, risk_df: pd.DataFrame) -> Dict[str, plt.Figure | None]:
    out = {
        "presupuesto": None,
        "plazo": None,
        "garantia": None,
        "costo_por_dia": None,
        "riesgos_total": None,
        "riesgos_severidad": None,
    }

    if numeric_df is None or numeric_df.empty:
        return {k: _empty_fig(k) for k in out.keys()}

    for c in ["documento","presupuesto_usd","plazo_dias","garantia_pct","anticipo_pct"]:
        if c not in numeric_df.columns:
            numeric_df[c] = pd.NA
    df = numeric_df.copy()

    out["presupuesto"] = _bar_if_possible(df["documento"], df["presupuesto_usd"], "Presupuesto (USD)", ylabel="USD")
    out["plazo"]       = _bar_if_possible(df["documento"], df["plazo_dias"], "Plazo (días)", ylabel="Días")
    out["garantia"]    = _bar_if_possible(df["documento"], df["garantia_pct"], "Garantía (%)", ylabel="%")

    # Costo por día = presupuesto / plazo
    try:
        safe_pres = pd.to_numeric(df["presupuesto_usd"], errors="coerce")
        safe_days = pd.to_numeric(df["plazo_dias"], errors="coerce").replace({0: pd.NA})
        cost_per_day = (safe_pres / safe_days).round(2)
        out["costo_por_dia"] = _bar_if_possible(
            df["documento"],
            cost_per_day,
            "Costo por día (USD/día)",
            ylabel="USD/día"
        )
    except Exception:
        out["costo_por_dia"] = _empty_fig("Costo por día (USD/día)")

    if risk_df is None or risk_df.empty:
        out["riesgos_total"] = _empty_fig("Riesgos totales por documento")
        out["riesgos_severidad"] = _empty_fig("Riesgos por severidad (apilado)")
    else:
        try:
            out["riesgos_total"] = _bar_if_possible(
                risk_df["documento"], risk_df["total_hallazgos"], "Riesgos totales por documento", ylabel="Total"
            )
        except Exception:
            out["riesgos_total"] = _empty_fig("Riesgos totales por documento")
        out["riesgos_severidad"] = _stacked_severity_bars(risk_df)

    return out

# -------------------- Estado para QA --------------------
_PIPELINE = None
_LAST_NUM = None
_LAST_RISK = None
_LAST_RANK = None
_LAST_SECTIONS = None
_QA_AGENT = None

def _get_pipeline():
    global _PIPELINE
    if _PIPELINE is None:
        _PIPELINE = RAGGraphPipeline(openai_api_key=OPENAI_API_KEY)
    return _PIPELINE

def _get_qa_agent():
    global _QA_AGENT
    if _QA_AGENT is None:
        _QA_AGENT = CompareNarratorAgent(api_key=OPENAI_API_KEY)
    return _QA_AGENT

def run_comparison(selected_files: List[str]):
    global _LAST_NUM, _LAST_RISK, _LAST_RANK, _LAST_SECTIONS

    names = selected_files or []
    if not names:
        empty = pd.DataFrame()
        return ("Selecciona al menos un archivo.", empty, empty, empty, empty, "", None, None, None, None, None, None)

    doc_paths = {}
    for nm in names:
        p = get_file_path(nm)
        if p:
            doc_paths[nm] = p

    pipe = _get_pipeline()
    results = pipe.run(doc_paths)

    comp_df = results.get("comparison_table", pd.DataFrame())
    num_df  = results.get("numeric_comparison", pd.DataFrame())
    alerts  = results.get("alerts", {})

    risk_df = pipe.comparator.build_risk_df(alerts)
    ranked  = pipe.comparator.rank_offers(num_df)

    # Guardamos para QA
    _LAST_NUM = num_df
    _LAST_RISK = risk_df
    _LAST_RANK = ranked
    _LAST_SECTIONS = results.get("sections") or {}

    # Narrativa LLM (sin cambios)
    try:
        from src.agents.compare_llm import CompareNarratorAgent
        narrator = CompareNarratorAgent(api_key=OPENAI_API_KEY)
        sections_lite = {}
        for doc, secs in (results.get("sections") or {}).items():
            obj = (secs.get("objeto del contrato","") or "")[:700]
            sections_lite[doc] = {"objeto del contrato": obj}
        narrative = narrator.summarize(num_df, risk_df, sections_lite)
    except Exception as e:
        narrative = f"(Narrativa no disponible: {e})"

    figs = _build_compare_plots(num_df, risk_df)

    return (
        f"Comparados: {', '.join(names)}",
        comp_df,
        num_df,
        risk_df,
        ranked,
        narrative,
        figs["presupuesto"],
        figs["plazo"],
        figs["garantia"],
        figs["costo_por_dia"],
        figs["riesgos_total"],
        figs["riesgos_severidad"],
    )




# -------------------- funciones de chat QA --------------------
def qa_respond(message, chat_history):
    """
    Responde preguntas sobre los resultados cargados (tras pulsar 'Comparar').
    Usa CompareNarratorAgent.qa(...)
    Soporta Chatbot con type='messages' (lista de dicts con role/content).
    """
    chat_history = chat_history or []

    if not message or not str(message).strip():
        return "", chat_history

    chat_history.append({"role": "user", "content": str(message)})

    if _LAST_NUM is None and _LAST_RISK is None and _LAST_RANK is None:
        bot = "Primero ejecuta la comparación para tener datos."
        chat_history.append({"role": "assistant", "content": bot})
        return "", chat_history

    try:
        agent = _get_qa_agent()
        answer = agent.qa(
            question=message,
            numeric_df=_LAST_NUM,
            risk_df=_LAST_RISK,
            ranking_df=_LAST_RANK,
            sections_by_doc=_LAST_SECTIONS
        )
        chat_history.append({"role": "assistant", "content": answer})
        return "", chat_history
    except Exception as e:
        chat_history.append({"role": "assistant", "content": f"(Error en QA: {e})"})
        return "", chat_history

# -------------------- UI --------------------
with gr.Blocks() as demo:
    gr.Markdown("## 🧮 Comparación de Oferentes (multi-documento)")

    with gr.Row():
        file_selector = gr.Dropdown(
            label="Seleccionar documentos",
            choices=_get_pdf_names(),
            multiselect=True,
            interactive=True,
        )
        refresh_btn = gr.Button("🔄 Refrescar", variant="secondary")
        run_btn = gr.Button("Comparar", variant="primary")

    status = gr.Textbox(label="Estado", lines=1)

    with gr.Tabs():
        with gr.Tab("Comparación (texto)"):
            comp = gr.Dataframe(label="Tabla comparativa (secciones)", interactive=False, wrap=True)
            numc = gr.Dataframe(label="Comparación numérica", interactive=False)
            riskc = gr.Dataframe(label="Comparación de riesgos (conteos)", interactive=False)
            ranking = gr.Dataframe(label="Ranking de oferentes", interactive=False)
            narrative = gr.Textbox(label="Resumen comparativo", lines=10)

        with gr.Tab("Gráficos"):
            pres_plot = gr.Plot(label="Presupuesto (USD)")
            plazo_plot = gr.Plot(label="Plazo (días)")
            gar_plot = gr.Plot(label="Garantía (%)")
            cpd_plot = gr.Plot(label="Costo por día (USD/día)")
            rt_plot  = gr.Plot(label="Riesgos totales por documento")
            rs_plot  = gr.Plot(label="Riesgos por severidad (apilado)")

        # -------------- pestaña de QA --------------
        with gr.Tab("QA del análisis"):
            qa_chat = gr.Chatbot(
                label="💬 Pregunta sobre el análisis",
                height=320,
                show_label=True,
                type="messages"
            )
            with gr.Row():
                qa_msg = gr.Textbox(
                    placeholder="Ej: ¿Quién tiene mejor score? | ¿Cuál propone menor costo por día? | ¿Qué documento tiene más riesgos altos?",
                    label="Pregunta",
                    lines=2,
                    scale=4
                )
                qa_btn = gr.Button("💬 Preguntar", variant="primary", scale=1)

            # wiring
            qa_btn.click(
                qa_respond,
                inputs=[qa_msg, qa_chat],
                outputs=[qa_msg, qa_chat]
            )
            qa_msg.submit(
                qa_respond,
                inputs=[qa_msg, qa_chat],
                outputs=[qa_msg, qa_chat]
            )

    refresh_btn.click(fn=refresh_choices, inputs=None, outputs=file_selector)
    demo.load(fn=refresh_choices, inputs=None, outputs=file_selector)

    run_btn.click(
        fn=run_comparison,
        inputs=[file_selector],
        outputs=[
            status, comp, numc, riskc, ranking, narrative,
            pres_plot, plazo_plot, gar_plot, cpd_plot, rt_plot, rs_plot
        ],
        show_progress="full",
    )
