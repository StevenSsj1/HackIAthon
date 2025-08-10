import gradio as gr
import pandas as pd
import sys
import os

# Aseguramos que src esté en el path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.config import OPENAI_API_KEY
from src.pipelines.rag_pipeline import RAGGraphPipeline

# Inicializamos el pipeline usando OpenAI (puedes pasar allowed_types si quieres reglas duras)
pipeline = RAGGraphPipeline(openai_api_key=OPENAI_API_KEY)

def analyze_documents(files):
    doc_paths = {os.path.basename(f.name): f.name for f in files}
    results = pipeline.run(doc_paths)

    section_tables, alert_tables = [], []
    names = list(results["sections"].keys())

    # Observaciones RUC
    ruc_check = results.get("ruc_check", {}) or {}

    for i in range(3):
        if i < len(names):
            nm = names[i]
            sec_df = pd.DataFrame(
                results["sections"][nm].items(),
                columns=["Sección", "Contenido"]
            )
            al_df = pd.DataFrame(
                [(k, "\n".join(v) if v else "OK") for k, v in results["alerts"][nm].items()],
                columns=["Sección", "Alertas"]
            )

            # Agregar fila RUC a la tabla de alertas
            rc = ruc_check.get(nm, {}) or {}
            ruc = rc.get("ruc", "")
            ok = rc.get("ok", False)
            reason = rc.get("reason") or ""
            if ruc:
                if ok:
                    al_df.loc[len(al_df)] = ["RUC", f"{ruc} ✅"]
                else:
                    al_df.loc[len(al_df)] = ["RUC", f"{ruc} ❌ {reason}"]
            else:
                al_df.loc[len(al_df)] = ["RUC", "No detectado en el documento"]

        else:
            sec_df = pd.DataFrame(columns=["Sección", "Contenido"])
            al_df  = pd.DataFrame(columns=["Sección", "Alertas"])

        section_tables.append(sec_df)
        alert_tables.append(al_df)

    # Texto resumen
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

    return (
        f"Procesados: {', '.join(names)}. {resumen_text}",
        section_tables[0], section_tables[1], section_tables[2],
        alert_tables[0], alert_tables[1], alert_tables[2],
        results["comparison_table"],
        results["numeric_comparison"],
    )

with gr.Blocks() as demo:
    gr.Markdown("## Demo MAS/RAG Licitaciones con LangGraph y OpenAI")
    files = gr.File(
        label="Sube documentos PDF",
        file_count="multiple",
        file_types=[".pdf"],
        type="filepath"
    )
    run_btn = gr.Button("Analizar")
    resumen = gr.Textbox(label="Resumen", lines=1)

    with gr.Tabs():
        with gr.Tab("Doc1"):
            sec1 = gr.Dataframe(label="Secciones Doc1", interactive=False)
            al1  = gr.Dataframe(label="Alertas Doc1", interactive=False)
        with gr.Tab("Doc2"):
            sec2 = gr.Dataframe(label="Secciones Doc2", interactive=False)
            al2  = gr.Dataframe(label="Alertas Doc2", interactive=False)
        with gr.Tab("Doc3"):
            sec3 = gr.Dataframe(label="Secciones Doc3", interactive=False)
            al3  = gr.Dataframe(label="Alertas Doc3", interactive=False)

    comp = gr.Dataframe(label="Tabla Comparativa", interactive=False)
    numc = gr.Dataframe(label="Comparación Numérica", interactive=False)

    run_btn.click(
        analyze_documents,
        inputs=[files],
        outputs=[
            resumen,
            sec1, sec2, sec3,
            al1, al2, al3,
            comp, numc
        ]
    )

if __name__ == "__main__":
    demo.launch()
