from langgraph.graph import StateGraph, START, END
from src.agents.extractor import ExtractorAgent
from src.agents.section_llm import SectionLLMAgent
from src.agents.verify import VerifyAgent
from src.agents.compare import ComparatorAgent
from src.utils.openai_llm import OpenAIProvider
from src.agents.ruc_agent import RUCComplianceAgent  # versión HTTP

class RAGGraphPipeline:
    def __init__(self, openai_api_key=None, use_llm_for_verify=False, allowed_types=None, http_timeout: int = 15):
        # Agentes
        self.extractor     = ExtractorAgent(api_key=openai_api_key,persist_dir=".chroma")
        self.openai_llm    = OpenAIProvider(api_key=openai_api_key)
        self.section_agent = SectionLLMAgent(self.openai_llm)
        self.verify_agent  = VerifyAgent(llm=self.openai_llm if use_llm_for_verify else None)
        self.comparator    = ComparatorAgent()
        self.ruc_agent     = RUCComplianceAgent(allowed_types=set(allowed_types or []), http_timeout=http_timeout)

        # Definición del grafo
        self.graph = StateGraph(dict, name="MAS-RAG-Pipeline")
        self.graph.add_node("extract",      self.extract)
        self.graph.add_node("section",      self.section)
        self.graph.add_node("verify",       self.verify)
        self.graph.add_node("ruc_validate", self.ruc_validate)
        self.graph.add_node("compare",      self.compare)

        # Conexiones
        self.graph.add_edge(START,         "extract")
        self.graph.add_edge("extract",     "section")
        self.graph.add_edge("section",     "verify")
        self.graph.add_edge("verify",      "ruc_validate")
        self.graph.add_edge("ruc_validate","compare")
        self.graph.add_edge("compare",     END)

        # Compilamos el grafo en un runner
        self.runner = self.graph.compile()

    def extract(self, state):
        texts = {
            name: self.extractor.extract_full_text(path)
            for name, path in state["doc_paths"].items()
        }

        # 2) Indexar/cargar VectorStore por archivo (rápido, cacheado) y exponer metadata
        chunks_by_doc = {}
        index_info_by_doc = {}
        doc_ids = {}

        for name, path in state["doc_paths"].items():
            # build_vectorstore NO re-embebea si ya existe (rápido)
            _ = self.extractor.build_vectorstore(path)

            # Chunks con metadata enriquecida, ya extraídos del índice (SIN re-chunkear)
            chunks = self.extractor.get_indexed_chunks(path)
            chunks_by_doc[name] = chunks

            # Info del índice (por si otro nodo quiere reabrir Chroma)
            index_info_by_doc[name] = self.extractor.get_collection_info(path)

            # Doc_id (md5 del archivo), útil para trazabilidad/filtros
            if chunks:
                doc_ids[name] = chunks[0].metadata.get("doc_id")

        state["texts"]      = texts
        state["chunks"]     = chunks_by_doc       # <- listo para tu SectionLLMAgent cuando lo necesites
        state["indexes"]    = index_info_by_doc   # <- {name: {"collection_name","persist_dir"}}
        state["doc_ids"]    = doc_ids
        return state

    def section(self, state):
        sections_per_doc_raw = {}
        sections_per_doc_clean = {}

        for name, text in state["texts"].items():
            retriever = self.extractor.get_retriever(state["doc_paths"][name])
            sec_agent = SectionLLMAgent(self.openai_llm, retriever=retriever, render_mode="summary")
            out = sec_agent.classify_sections(text, chunks=state["chunks"].get(name))

            # soporta ambas formas (por si no activas clean/summary)
            if isinstance(out, dict) and "sections_raw" in out:
                sections_per_doc_raw[name] = out["sections_raw"]
                sections_per_doc_clean[name] = out.get("sections_clean", out["sections_raw"])
            else:
                # compat: si devolviera solo dict de secciones
                sections_per_doc_raw[name] = out
                sections_per_doc_clean[name] = out

        # usa 'clean' para UI / verify; conserva raw para auditoría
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
        state["comparison_table"]    = self.comparator.compare(state["sections"])
        state["numeric_comparison"]  = self.comparator.compare_numeric(state["sections"])
        return state

    def run(self, doc_paths):
        initial_state = {"doc_paths": doc_paths}
        # Ejecutamos el grafo compilado
        return self.runner.invoke(initial_state)