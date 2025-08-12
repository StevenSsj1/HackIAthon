from langgraph.graph import StateGraph, START, END
from src.agents.extractor import ExtractorAgent
from src.agents.section_llm import SectionLLMAgent
from src.agents.verify import VerifyAgent
from src.agents.compare import ComparatorAgent
from src.utils.openai_llm import OpenAIProvider
from src.agents.ruc_agent import RUCComplianceAgent
from src.agents.align_sheets import AlignmentAgent

class RAGGraphPipeline:
    def __init__(
        self,
        openai_api_key=None,
        use_llm_for_verify=True,
        allowed_types=None,
        http_timeout: int = 15,
        compare_with_llm: bool = True,
    ):
        # Agentes
        self.extractor     = ExtractorAgent(api_key=openai_api_key, persist_dir=".chroma")
        self.openai_llm    = OpenAIProvider(api_key=openai_api_key)
        self.section_agent = SectionLLMAgent(self.openai_llm)
        self.verify_agent  = VerifyAgent(llm=self.openai_llm if use_llm_for_verify else None)
        self.comparator    = ComparatorAgent(api_key=openai_api_key)
        self.ruc_agent     = RUCComplianceAgent(allowed_types=set(allowed_types or []), http_timeout=http_timeout)
        self.align_agent   = AlignmentAgent(llm=self.openai_llm, extractor=self.extractor, api_key=openai_api_key)

        # Flag para narrativa con LLM en compare()
        self.compare_with_llm = compare_with_llm

        # Definición del grafo
        self.graph = StateGraph(dict, name="MAS-RAG-Pipeline")
        self.graph.add_node("extract",      self.extract)
        self.graph.add_node("section",      self.section)
        self.graph.add_node("verify",       self.verify)
        self.graph.add_node("ruc_validate", self.ruc_validate)
        self.graph.add_node("compare",      self.compare)
        self.graph.add_node("align",        self.align)

        # Conexiones
        self.graph.add_edge(START,         "extract")
        self.graph.add_edge("extract",     "section")
        self.graph.add_edge("section",     "verify")
        self.graph.add_edge("verify",      "ruc_validate")
        self.graph.add_edge("ruc_validate","compare")
        self.graph.add_edge("compare",     "align")
        self.graph.add_edge("align",       END)

        # Compilamos el grafo en un runner
        self.runner = self.graph.compile()

    def extract(self, state):
        texts, chunks_by_doc, index_info_by_doc, doc_ids, retrievers = {}, {}, {}, {}, {}
        for name, path in state["doc_paths"].items():
            texts[name]  = self.extractor.extract_full_text(path)
            _ = self.extractor.build_vectorstore(path)          # idempotente
            chunks = self.extractor.get_indexed_chunks(path)    # cache en memoria
            chunks_by_doc[name] = chunks
            index_info_by_doc[name] = self.extractor.get_collection_info(path)
            if chunks:
                doc_ids[name] = chunks[0].metadata.get("doc_id")
            retrievers[name] = self.extractor.get_retriever(path)  # construido 1 vez

        state.update({
            "texts": texts,
            "chunks": chunks_by_doc,
            "indexes": index_info_by_doc,
            "doc_ids": doc_ids,
            "retrievers": retrievers,
        })
        return state

    def section(self, state):
        sections_per_doc_raw = {}
        sections_per_doc_clean = {}

        for name, text in state["texts"].items():
            # retriever = self.extractor.get_retriever(state["doc_paths"][name])
            retriever = state["retrievers"][name]
            sec_agent = SectionLLMAgent(self.openai_llm, retriever=retriever, render_mode="summary")
            out = sec_agent.classify_sections(text, chunks=state["chunks"].get(name))

            if isinstance(out, dict) and "sections_raw" in out:
                sections_per_doc_raw[name] = out["sections_raw"]
                sections_per_doc_clean[name] = out.get("sections_clean", out["sections_raw"])
            else:
                sections_per_doc_raw[name] = out
                sections_per_doc_clean[name] = out

        state["sections_raw"] = sections_per_doc_raw
        state["sections"]     = sections_per_doc_clean
        return state

    def verify(self, state):
        state["alerts"] = {
            name: self.verify_agent.validate(sections)
            for name, sections in state["sections"].items()
        }
        return state

    def ruc_validate(self, state):
        """
        Consulta el SRI vía HTTP y cruza con un resumen obtenido con RAG
        usando ExtractorAgent.answer_query() (siempre que esté disponible).
        """
        rucs, checks = {}, {}
        for name, sections in state["sections"].items():
            pdf_path = state["doc_paths"][name]

            def answer_query_fn(q: str, _path=pdf_path):
                return self.extractor.answer_query(_path, q)

            result = self.ruc_agent.run(sections, answer_query_fn=answer_query_fn)
            checks[name] = result
            rucs[name] = result.get("ruc") or None

        state["rucs"] = rucs
        state["ruc_check"] = checks
        return state

    def compare(self, state):
        # tabla texto (igual)
        wide_df = self.comparator.compare(state["sections"])

        # numérico usando LLM (+ fallback automático del agente nuevo)
        num_df  = self.comparator.compare_numeric(state["sections"], use_llm=True)

        # ranking sobre num_df
        ranked  = self.comparator.rank_offers(num_df)

        # NUEVO: DF de riesgos a partir de alerts (Verify)
        alerts  = state.get("alerts", {}) or {}
        risk_df = self.comparator.build_risk_df(alerts)

        narrative = ""
        if self.compare_with_llm:
            from src.agents.compare_llm import CompareNarratorAgent
            narrator = CompareNarratorAgent(api_key=self.openai_llm.api_key)

            # objeto corto por doc (para contexto del LLM)
            sections_lite = {}
            for doc, secs in state["sections"].items():
                obj = (secs.get("objeto del contrato", "") or "")[:700]
                sections_lite[doc] = {"objeto del contrato": obj}

            # OJO: si tu CompareNarratorAgent nuevo pide risk_df:
            narrative = narrator.summarize(num_df, risk_df, sections_lite)

        # guardar todo en el estado
        state["comparison_table"]     = wide_df
        state["numeric_comparison"]   = num_df
        state["risk_comparison"]      = risk_df   # <- NUEVO para la UI
        state["ranking"]              = ranked
        state["comparison_narrative"] = narrative
        return state
    
    def align(self, state):
        """
        Alinea Pliego vs Contrato solo si hay EXACTAMENTE 2 documentos.
        Rellena alignment_table, alignment_numeric, alignment_narrative (o error).
        No toca la comparación multi-oferentes existente.
        """
        names = list(state["sections"].keys())
        state["alignment_table"]     = None
        state["alignment_numeric"]   = None
        state["alignment_narrative"] = ""
        state["alignment_error"]     = None

        if len(names) != 2:
            # Nada que alinear si no son 2 docs
            return state

        # Heurística simple por nombre de archivo; si ya guardas doc_type en metadata, úsalo aquí
        def _guess_pair(n1, n2):
            a, b = n1.lower(), n2.lower()
            if "contrat" in a and "plieg" in b: return (n2, n1)
            if "contrat" in b and "plieg" in a: return (n1, n2)
            return (n1, n2)  # fallback: primero pliego, segundo contrato

        pliego_name, contrato_name = _guess_pair(names[0], names[1])

        try:
            result = self.align_agent.compare_pair(
                pliego_name=pliego_name,
                contrato_name=contrato_name,
                sections=state["sections"],     # secciones "clean" del SectionLLMAgent
                chunks=state["chunks"],         # chunks con metadata.section/page
                doc_paths=state["doc_paths"],
            )
            state["alignment_table"]     = result.get("alignment_table")
            state["alignment_numeric"]   = result.get("numeric_alignment")
            state["alignment_narrative"] = result.get("alignment_narrative")
        except Exception as e:
            state["alignment_error"] = str(e)

        return state


    def run(self, doc_paths):
        initial_state = {"doc_paths": doc_paths}
        return self.runner.invoke(initial_state)
