# ===============================
# FILE: app_tp3.py  (multi-índice por CV)
# ===============================
from __future__ import annotations
import os, io, uuid, tempfile
from typing import Dict, List, Tuple

import streamlit as st

from config import load_config
from embedder import Embedder
from store import PineconeStore
from loader import PDFLoader
from chunker import TextChunker
from llm import GroqLLM
from prompt import RAGPromptBuilder
from pipeline import RAGPipeline

from agents.router import build_alias_map, extract_people, DEFAULT_PERSON

# -------------------------------
# SETUP
# -------------------------------
st.set_page_config(page_title="TP3 – Agentes (multi-índice)", page_icon="🧑‍🤝‍🧑", layout="wide")
cfg = load_config()

# Componentes base (compartidos)
embedder = Embedder(cfg.embed_model)
llm = GroqLLM(api_key=cfg.groq_api_key, model_name=cfg.model_name, temperature=cfg.temperature, max_tokens=cfg.max_tokens)

# -------------------------------
# HELPERS
# -------------------------------

def ensure_index(index_name: str):
    # Creamos un store temporal solo para asegurar el índice
    tmp = PineconeStore(api_key=cfg.pinecone_api_key, cloud=cfg.pinecone_cloud, region=cfg.pinecone_region, index_name=index_name)
    tmp.ensure_index(dimension=embedder.dim)


def upsert_cv_into_index(index_name: str, person: str, file_bytes: bytes, source_name: str, chunk_size: int, overlap: int) -> int:
    text = PDFLoader.load_pdf(file_bytes)
    chunks = TextChunker.split(text, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        return 0
    base_meta = {"doc_id": f"{person}-{uuid.uuid4().hex[:6]}", "source": source_name, "person": person}
    store = PineconeStore(api_key=cfg.pinecone_api_key, cloud=cfg.pinecone_cloud, region=cfg.pinecone_region, index_name=index_name)
    ensure_index(index_name)
    n = store.upsert_chunks(chunks, base_meta, embedder)
    return n


def run_agent_for_person(person: str, index_name: str, query: str, top_k: int) -> Tuple[str, List[dict]]:
    # Para cada persona instanciamos un store y una pipeline que apunte a SU índice
    store = PineconeStore(api_key=cfg.pinecone_api_key, cloud=cfg.pinecone_cloud, region=cfg.pinecone_region, index_name=index_name)
    pipeline = RAGPipeline(store=store, embedder=embedder, llm=llm, top_k=top_k)
    # Sin metadata_filter: cada índice contiene solo el CV de esa persona
    answer, docs = pipeline.answer(query)
    return answer, docs


def merge_answers(query: str, per_agent: Dict[str, str]) -> str:
    blocks = "\n\n".join([f"[{p.upper()}]\n{ans}" for p, ans in per_agent.items()])
    messages = [
        {"role": "system", "content": "Eres un analista que compara y fusiona respuestas de distintos CVs sin mezclar hechos. Indica diferencias y vacíos."},
        {"role": "user", "content": f"Pregunta: {query}\n\nRespuestas por persona:\n{blocks}\n\nDevuelve un resumen comparativo con atribución clara por persona."},
    ]
    return llm.chat(messages)


# -------------------------------
# SIDEBAR – Config / Mapas
# -------------------------------
st.sidebar.title("TP3 – Agentes por Persona (multi-índice)")
st.sidebar.caption("Cada persona → su propio índice de Pinecone")

# Personas
default_people = [DEFAULT_PERSON, "Jonathan", "Juan", "Pablo"]
people_str = st.sidebar.text_input("Personas (coma)", value=",".join(default_people))
people: List[str] = [p.strip() for p in people_str.split(",") if p.strip()]

# Mapa persona → índice (editable)
def _suggest_index_name(p: str) -> str:
    base = p.lower().strip().replace(" ", "-")
    base = "".join(ch for ch in base if ch.isalnum() or ch in ["-","_"])
    if not base:
        base = "cv"
    if not base.startswith("cv-"):
        base = f"cv-{base}"
    return base

suggested = {p: _suggest_index_name(p) for p in people}
map_str_default = "\n".join([f"{p}:{suggested[p]}" for p in people])
map_str = st.sidebar.text_area("Mapa persona→índice (uno por línea, formato 'Persona:indice')", value=map_str_default, height=140)

INDEX_MAP: Dict[str, str] = {}
for line in map_str.splitlines():
    if ":" in line:
        k, v = line.split(":", 1)
        k, v = k.strip(), v.strip()
        if k and v:
            INDEX_MAP[k] = v

# Parámetros
top_k = st.sidebar.number_input("top_k", 1, 10, cfg.top_k)
chunk_size = st.sidebar.number_input("chunk_size", 200, 2000, cfg.chunk_size, 50)
overlap = st.sidebar.number_input("overlap", 0, 500, cfg.overlap, 10)

# -------------------------------
# SIDEBAR – Indexación por persona/índice
# -------------------------------
st.sidebar.subheader("Indexar CVs en su índice correspondiente")
uploaded = st.sidebar.file_uploader("Sube CVs (PDF)", type=["pdf"], accept_multiple_files=True)
clear_indices = st.sidebar.checkbox("Vaciar índices antes de subir", value=False)

if uploaded and st.sidebar.button("(Re)indexar"):
    # Limpieza opcional
    if clear_indices:
        from pinecone import Pinecone
        pc = Pinecone(api_key=cfg.pinecone_api_key)
        for person, idx_name in INDEX_MAP.items():
            try:
                pc.Index(idx_name).delete(delete_all=True)
            except Exception:
                pass
    # Indexación
    total = 0
    for f in uploaded:
        name_guess = os.path.splitext(os.path.basename(f.name))[0]
        target_person = next((p for p in people if p.lower() in name_guess.lower()), DEFAULT_PERSON)
        idx_name = INDEX_MAP.get(target_person)
        if not idx_name:
            continue
        total += upsert_cv_into_index(idx_name, target_person, f.read(), f.name, chunk_size, overlap)
    st.sidebar.success(f"Indexados {total} fragmentos en total.")

# -------------------------------
# MAIN – Chat
# -------------------------------
st.title("🧑‍🤝‍🧑 TP3 – Agentes sobre RAG (multi-índice)")
st.markdown("Pregunta por una o varias personas; cada agente usa **su propio índice**.")

alumno_alias = st.text_input("Alias real del Alumno (opcional)", value="")
question = st.text_input("Escribe tu consulta", placeholder="¿Cuál fue su última experiencia laboral?")
ask = st.button("Preguntar", type="primary")

if ask and question.strip():
    alias_map = build_alias_map(people, alumno_alias or None)
    targets = extract_people(question, people, alias_map)

    per_agent_answers: Dict[str, str] = {}
    per_agent_docs: Dict[str, List[dict]] = {}

    for p in targets:
        idx_name = INDEX_MAP.get(p)
        if not idx_name:
            per_agent_answers[p] = f"(No hay índice configurado para {p})"
            per_agent_docs[p] = []
            continue
        ans, docs = run_agent_for_person(p, idx_name, question, top_k)
        per_agent_answers[p] = ans
        per_agent_docs[p] = docs

    if len(per_agent_answers) == 1:
        who = targets[0]
        st.subheader(f"Agente: {who}")
        st.write(per_agent_answers[who])
    else:
        st.subheader("Agentes: " + ", ".join(targets))
        merged = merge_answers(question, per_agent_answers)
        st.write(merged)

    with st.expander("📚 Contexto recuperado"):
        for p, docs in per_agent_docs.items():
            st.markdown(f"**{p}** — {len(docs)} fragmentos")
            for d in docs:
                st.write(d.get("texto") or "")
                st.caption(str(d.get("metadata") or {}))
                st.markdown("---")






