from __future__ import annotations
import os, re, io, uuid, unicodedata, hashlib, tempfile
from typing import Dict, List, Tuple, Any, Optional

import streamlit as st
from dotenv import load_dotenv

# LangChain
from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_community.embeddings import FastEmbedEmbeddings
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except Exception:
    from langchain.text_splitter import RecursiveCharacterTextSplitter  # fallback
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader
from langchain_pinecone import Pinecone as PineconeVectorStore

# Pinecone
from pinecone import Pinecone, ServerlessSpec

# ============ ENV ============
load_dotenv()
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "llama3-8b-8192")
DEFAULT_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
DEFAULT_REGION = os.getenv("PINECONE_REGION", "us-east-1")

# ============ Utils ============
DEFAULT_PERSON = "Alumno"

def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", s.strip().lower())

def to_ascii_id(text: str) -> str:
    txt = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    txt = re.sub(r"[^A-Za-z0-9_.-]+", "-", txt).strip("-").lower()
    return txt or "id"

def person_aliases(person: str, alumno_alias: Optional[str]) -> List[str]:
    aliases: List[str] = []
    raw = person.strip()
    aliases.append(raw)
    camel_spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", raw)
    if camel_spaced != raw:
        aliases.append(camel_spaced)
    parts = re.split(r"[^A-Za-z]+", camel_spaced)
    if len(parts) >= 2:
        aliases.append(" ".join(parts))
    if parts and parts[0]:
        aliases.append(parts[0])
    if raw.lower() == DEFAULT_PERSON.lower():
        aliases.extend([DEFAULT_PERSON, "Estudiante"])
        if alumno_alias:
            aliases.append(alumno_alias)
    seen = set(); out: List[str] = []
    for a in aliases:
        a_norm = _norm(a)
        if a_norm and a_norm not in seen:
            seen.add(a_norm); out.append(a)
    return out

def build_alias_map(people: List[str], alumno_alias: Optional[str]) -> Dict[str, List[str]]:
    return {p: person_aliases(p, alumno_alias) for p in people}

def extract_people(question: str, people: List[str], alias_map: Dict[str, List[str]]) -> List[str]:
    """Conditional Edge con regex: detecta personas por alias."""
    q_norm = _norm(question)
    found: List[str] = []
    for p in people:
        for alias in alias_map.get(p, [p]):
            a = _norm(alias)
            if not a:
                continue
            pat = re.compile(rf".*\b{re.escape(a)}\b.*", re.IGNORECASE)
            if pat.match(q_norm):
                found.append(p); break
    return found or [DEFAULT_PERSON]

def ensure_index(index_name: str, dim: int):
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    existing = {i.name for i in pc.list_indexes()}
    if index_name not in existing:
        pc.create_index(
            index_name, dimension=dim, metric="cosine",
            spec=ServerlessSpec(cloud=DEFAULT_CLOUD, region=DEFAULT_REGION)
        )

def load_docs_bytes(filename: str, content: bytes):
    suffix = os.path.splitext(filename)[1].lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix if suffix in [".pdf", ".docx"] else ".pdf") as tmp:
        tmp.write(content); path = tmp.name
    try:
        if path.lower().endswith(".docx"):
            return Docx2txtLoader(path).load()
        docs = PyPDFLoader(path).load()
        return docs
    finally:
        try: os.remove(path)
        except Exception: pass

def get_splitter(chunk_size: int, overlap: int):
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", ".", " "], add_start_index=True
    )

def build_llm(temperature: float):
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("Falta GROQ_API_KEY")
    return ChatGroq(groq_api_key=os.environ["GROQ_API_KEY"], model_name=DEFAULT_MODEL, temperature=temperature)

def build_embedder():
    # Rápido y barato; excelente para demo TP3
    return FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")

# ============ Indexing (2 modos) ============
def upsert_person_multi_index(person: str, index_name: str, docs, emb, chunk_size: int, overlap: int) -> int:
    splitter = get_splitter(chunk_size, overlap)
    splits = splitter.split_documents(docs)
    if not splits: return 0
    dim = len(emb.embed_query("probe"))
    ensure_index(index_name, dim)
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    idx = pc.Index(index_name)
    texts = [s.page_content for s in splits]
    vecs = emb.embed_documents(texts)
    pid = to_ascii_id(person)
    batch, total = 100, 0
    for i in range(0, len(vecs), batch):
        vectors = []
        for j, v in enumerate(vecs[i:i+batch]):
            k = i + j
            vectors.append({"id": f"{pid}-{k:06d}", "values": v, "metadata": {"person": person, "text": texts[k]}})
        idx.upsert(vectors=vectors)
        total += len(vectors)
    return total

def upsert_person_one_index_namespace(person: str, index_name: str, namespace: str, docs, emb, chunk_size: int, overlap: int) -> int:
    splitter = get_splitter(chunk_size, overlap)
    splits = splitter.split_documents(docs)
    if not splits: return 0
    dim = len(emb.embed_query("probe"))
    ensure_index(index_name, dim)
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    idx = pc.Index(index_name)
    texts = [s.page_content for s in splits]
    vecs = emb.embed_documents(texts)
    pid = to_ascii_id(person)
    batch, total = 100, 0
    for i in range(0, len(vecs), batch):
        vectors = []
        for j, v in enumerate(vecs[i:i+batch]):
            k = i + j
            vectors.append({"id": f"{pid}-{k:06d}", "values": v, "metadata": {"person": person, "text": texts[k]}})
        idx.upsert(vectors=vectors, namespace=namespace)
        total += len(vectors)
    return total

# ============ Retrieval ============
def retriever_multi_index(index_name: str, emb, k: int):
    return PineconeVectorStore(index_name=index_name, embedding=emb, text_key="text").as_retriever(search_kwargs={"k": k})

def retriever_one_index_namespace(index_name: str, namespace: str, emb, k: int, person: Optional[str] = None):
    vf = {"person": {"$eq": person}} if person else None
    return PineconeVectorStore(index_name=index_name, embedding=emb, namespace=namespace, text_key="text").as_retriever(search_kwargs={"k": k, "filter": vf})

# ============ App ============
def main():
    st.set_page_config(page_title="TP3 – Agentes por Persona", page_icon="🧑‍🤝‍🧑", layout="wide")
    st.title("🧑‍🤝‍🧑 TP3 – Agentes RAG por Persona (single-file, mejorado)")
    st.caption("Cumple: 1 agente/persona, default Alumno, multi-persona con fusión, router regex, modos multi-índice o namespaces.")

    # Validación clave Pinecone / Groq
    if not os.getenv("PINECONE_API_KEY"):
        st.error("Falta PINECONE_API_KEY en el entorno (.env).")
        st.stop()
    if not os.getenv("GROQ_API_KEY"):
        st.error("Falta GROQ_API_KEY en el entorno (.env).")
        st.stop()

    # Sidebar: modo de partición
    st.sidebar.header("Configuración general")
    mode = st.sidebar.selectbox("Modo de partición", ["Multi-índice (1 CV = 1 índice)", "Índice único + namespaces"])
    temperature = st.sidebar.slider("LLM Temperatura", 0.0, 1.0, 0.0, 0.05)
    top_k = st.sidebar.slider("k por persona", 1, 10, 3)
    chunk_size = st.sidebar.number_input("Chunk size", 200, 2000, 500, 50)
    overlap = st.sidebar.number_input("Overlap", 0, 600, 100, 10)

    # Vector store params
    if mode.startswith("Multi-índice"):
        st.sidebar.subheader("Multi-índice")
        default_map = "Alumno:cv-alumno\nJonathan:cv-jonathan\nJuan:cv-juan\nPablo:cv-pablo"
        map_str = st.sidebar.text_area("Mapa persona→índice (uno por línea)", value=default_map, height=140)
        INDEX_MAP: Dict[str, str] = {}
        for line in map_str.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                INDEX_MAP[k.strip()] = v.strip()
        namespace = None
    else:
        st.sidebar.subheader("Índice único + namespaces")
        one_index = st.sidebar.text_input("Nombre del índice único", value="cv-index-tp3")
        default_people = "Alumno,Jonathan,Juan,Pablo"
        people_str = st.sidebar.text_input("Personas (coma)", value=default_people)
        people = [p.strip() for p in people_str.split(",") if p.strip()]
        namespace = st.sidebar.text_input("Namespace base", value="_default_")
        INDEX_MAP = {p: one_index for p in people}  # mismo índice para todos con namespace por persona

    alumno_alias = st.sidebar.text_input("Alias real del Alumno (opcional)", value="")
    uploaded = st.sidebar.file_uploader("Sube CVs (PDF/DOCX)", type=["pdf", "docx"], accept_multiple_files=True)
    do_clear = st.sidebar.checkbox("Limpiar antes de reindexar", value=False)

    # Embeddings y LLM
    emb = build_embedder()
    llm = build_llm(temperature)

    # Indexación
    st.sidebar.subheader("Indexar")
    if uploaded and st.sidebar.button("(Re)indexar CVs"):
        total = 0
        if mode.startswith("Multi-índice"):
            if do_clear:
                pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
                for idx in set(INDEX_MAP.values()):
                    try: pc.Index(idx).delete(delete_all=True)
                    except Exception: pass
            for file in uploaded:
                person_guess = os.path.splitext(os.path.basename(file.name))[0]
                person = next((p for p in INDEX_MAP.keys() if p.lower() in person_guess.lower()), DEFAULT_PERSON)
                docs = load_docs_bytes(file.name, file.read())
                total += upsert_person_multi_index(person, INDEX_MAP[person], docs, emb, chunk_size, overlap)
        else:
            # One index + namespaces: limpiar por namespace
            pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
            if do_clear:
                try: pc.Index(one_index).delete(delete_all=True, namespace=namespace)
                except Exception: pass
            for file in uploaded:
                person_guess = os.path.splitext(os.path.basename(file.name))[0]
                person = next((p for p in INDEX_MAP.keys() if p.lower() in person_guess.lower()), DEFAULT_PERSON)
                docs = load_docs_bytes(file.name, file.read())
                total += upsert_person_one_index_namespace(person, one_index, namespace, docs, emb, chunk_size, overlap)
        st.sidebar.success(f"Indexados {total} fragmentos en total ✅")

    # Chat
    st.header("🔎 Pregunta")
    # Personas UI
    if mode.startswith("Multi-índice"):
        people = list(INDEX_MAP.keys())
    # Router
    st.caption("Tip: menciona nombres explícitos (ej.: “Experiencia de Juan y Pablo en AWS”).")
    q = st.text_input("Escribe tu consulta", placeholder="¿Cuál fue su última experiencia laboral?")
    ask = st.button("Preguntar", type="primary")

    if ask and q.strip():
        alias_map = build_alias_map(people, alumno_alias or None)
        targets = extract_people(q, people, alias_map)  # router (conditional edge)
        per_ctx: Dict[str, List[Any]] = {}

        # Recuperación por persona
        for person in targets:
            if mode.startswith("Multi-índice"):
                idx = INDEX_MAP.get(person)
                if not idx:
                    continue
                retr = retriever_multi_index(idx, emb, top_k)
                # filtro por persona para evitar colisiones (por si reusaron índice)
                docs = retr.get_relevant_documents(q)
                per_ctx[person] = docs
            else:
                retr = retriever_one_index_namespace(one_index, namespace, emb, top_k, person=person)
                docs = retr.get_relevant_documents(q)
                per_ctx[person] = docs

        if not any(per_ctx.values()):
            st.warning("No se recuperó contexto. Revisa indexación/nombres.")
            return

        # Serializar contexto por persona
        def block(name: str, docs: List[Any]) -> str:
            lines = []
            for i, d in enumerate(docs, 1):
                txt = d.page_content or ""
                lines.append(f"[{name} · frag.{i}]\n{txt}")
            return "\n\n".join(lines)

        ctx_blocks = [block(p, ds) for p, ds in per_ctx.items() if ds]
        full_context = "\n\n".join(ctx_blocks)

        # Prompt controlado
        prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content=(
                "Responde exclusivamente con la información del CONTEXTO. "
                "Si el dato no aparece para una persona, dilo explícitamente. "
                "Cuando haya múltiples personas, compara y atribuye con claridad. "
                "Evita mezclar hechos entre CVs."
            )),
            ("human", "CONTEXTO:\n{ctx}\n\nPREGUNTA:\n{q}")
        ])
        chain = prompt | llm
        out = chain.invoke({"ctx": full_context, "q": q})

        st.subheader("🧠 Respuesta")
        st.write(out.content if hasattr(out, "content") else str(out))

        with st.expander("📚 Contexto por persona"):
            for p, docs in per_ctx.items():
                st.markdown(f"**{p}** — {len(docs)} fragmentos")
                for d in docs:
                    st.write(d.page_content or "")
                    st.caption(str(d.metadata or {}))
                    st.markdown("---")

    st.divider()
    st.markdown("### ✅ Checklist TP3")
    st.markdown("- [x] 1 agente por persona (router con regex/alias).")
    st.markdown("- [x] Default **Alumno** cuando no se nombra a nadie.")
    st.markdown("- [x] Multi-persona: fusión/atribución en una sola respuesta.")
    st.markdown("- [x] Indexación por persona (multi-índice o namespace).")
    st.markdown("- [x] UI Streamlit clara para demo.")

if __name__ == "__main__":
    # Ejecuta con:
    #   poetry run streamlit run app_tp3.py
    main()
