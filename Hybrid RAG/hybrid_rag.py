import json
import os
import pickle
import re
import faiss
import numpy as np
import requests
import streamlit as st
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from neo4j import GraphDatabase
from openai import OpenAI
from rank_bm25 import BM25Okapi
from pathlib import Path

GENAI_ROOT = Path(__file__).resolve().parent.parent 
load_dotenv(GENAI_ROOT / ".env")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
URL = "https://agritech.tnau.ac.in/expert_system/paddy/Schemes.html"
EMBED_MODEL = "text-embedding-3-small"
NEO4J_DB = os.getenv("NEO4J_DATABASE", "neo4j")

DATA_DIR = "data"
RAW_FILE = os.path.join(DATA_DIR, "rawdata.txt")
GRAPH_JSON_FILE = os.path.join(DATA_DIR, "extracted_graph.json")
FAISS_DIR = os.path.join(DATA_DIR, "faiss_store")
FAISS_INDEX_FILE = os.path.join(FAISS_DIR, "index.faiss")
CHUNKS_PKL_FILE = os.path.join(FAISS_DIR, "chunks.pkl")


# ─────────────────────────────────────────────
# HELPER FUNCTIONS (Scraping, Chunking, Graph, Vector, BM25)
# ─────────────────────────────────────────────
def tokenize(text):
    return re.findall(r"\w+", text.lower())


def scrape_and_save(url=URL, output_path=RAW_FILE):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }
    response = requests.get(url, headers=headers, timeout=15)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav"]):
        tag.decompose()

    raw_text = soup.get_text(separator="\n")
    lines = (line.strip() for line in raw_text.splitlines())
    clean_text = "\n".join(line for line in lines if line)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(clean_text)
    return output_path


def load_data(path=RAW_FILE, chunk_size=1500, overlap=200):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def extract(ai, chunk):
    prompt = f"""Extract agricultural scheme entities and relationships from the text below.

Use ONLY these entity types:
- Scheme, Category, Level, State, District, Agency, Officer, Beneficiary, Crop, Component, Benefit

Use ONLY these relationship types:
- BELONGS_TO_LEVEL, UNDER_CATEGORY, IMPLEMENTED_IN, OPERATES_IN_DISTRICT, EXCLUDES_DISTRICT,
  SPONSORS, IMPLEMENTS, CONTACT_OFFICER, WORKS_FOR, SUPPLIES, TARGETS_BENEFICIARY,
  HAS_ALLOCATION, PROVIDES_BENEFIT, SUPPORTS_CROP, COVERS_COMPONENT, HIRES_OUT, SETS_PRICE

Return ONLY valid JSON matching this EXACT structure and key names:
{{
  "entities": [
    {{"name": "Seed Multiplication Scheme of Paddy", "type": "Scheme"}},
    {{"name": "Tamil Nadu", "type": "State"}}
  ],
  "relations": [
    {{"source": "Seed Multiplication Scheme of Paddy", "relation": "IMPLEMENTED_IN", "target": "Tamil Nadu"}}
  ]
}}

Rules:
1. Use the exact keys: "name", "type" for entities, and "source", "relation", "target" for relations.
2. Every relation's "source" and "target" must match an exact "name" in the "entities" list.
3. If no entities exist, return {{"entities": [], "relations": []}}.

Text:
{chunk}"""

    res = ai.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        response_format={"type": "json_object"},
    )
    try:
        return json.loads(res.choices[0].message.content.strip())
    except json.JSONDecodeError:
        return {"entities": [], "relations": []}


def save_graph_json(entities, relations, output_path=GRAPH_JSON_FILE):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            {"entities": entities, "relations": relations},
            f,
            indent=2,
            ensure_ascii=False,
        )


def graph_has_data(db):
    def _count(tx):
        rec = tx.run("MATCH (n:Entity) RETURN count(n) AS cnt").single()
        return bool(rec and rec["cnt"] > 0)

    with db.session(database=NEO4J_DB) as s:
        return s.execute_read(_count)


def store_graph(db, json_path=GRAPH_JSON_FILE):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    entities = data.get("entities", [])
    relations = data.get("relations", [])

    def _write_batch(tx, ents, rels):
        for e in ents:
            name = e.get("name")
            if not name:
                continue
            tx.run(
                "MERGE (n:Entity {name: $name}) SET n.type = $type",
                name=name,
                type=e.get("type", "Entity"),
            )
        for r in rels:
            src = r.get("source")
            rel = r.get("relation") or r.get("relationship") or r.get("type")
            tgt = r.get("target")
            if not (src and rel and tgt):
                continue
            tx.run(
                """
                MATCH (a:Entity {name: $src}), (b:Entity {name: $tgt})
                MERGE (a)-[:RELATES {type: $rel}]->(b)
                """,
                src=src,
                rel=rel,
                tgt=tgt,
            )

    with db.session(database=NEO4J_DB) as s:
        s.execute_write(_write_batch, entities, relations)


def get_embeddings(ai, texts):
    res = ai.embeddings.create(model=EMBED_MODEL, input=texts)
    vectors = np.array([item.embedding for item in res.data], dtype="float32")
    faiss.normalize_L2(vectors)
    return vectors


def vector_store_has_data():
    return os.path.exists(FAISS_INDEX_FILE) and os.path.exists(CHUNKS_PKL_FILE)


def build_and_save_vector_store(ai, chunks):
    os.makedirs(FAISS_DIR, exist_ok=True)
    vectors = get_embeddings(ai, chunks)
    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    faiss.write_index(index, FAISS_INDEX_FILE)
    with open(CHUNKS_PKL_FILE, "wb") as f:
        pickle.dump(chunks, f)


def load_vector_and_bm25():
    index = faiss.read_index(FAISS_INDEX_FILE)
    with open(CHUNKS_PKL_FILE, "rb") as f:
        chunks = pickle.load(f)
    tokenized_chunks = [tokenize(c) for c in chunks]
    bm25 = BM25Okapi(tokenized_chunks)
    return index, chunks, bm25


# ─────────────────────────────────────────────
# CACHED INITIALIZATION (Runs only ONCE per server start)
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner="Initializing Hybrid RAG (Neo4j + FAISS + BM25)...")
def init_pipeline():
    ai = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    # Connection health settings to prevent AuraDB idle SessionExpired errors
    db = GraphDatabase.driver(
        os.getenv("NEO4J_URI"),
        auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD")),
        max_connection_lifetime=200,
        liveness_check_timeout=10,
        connection_timeout=30,
        keep_alive=True,
    )

    status_log = []

    # 1. Scrape
    if not os.path.exists(RAW_FILE):
        scrape_and_save()
        status_log.append("🌐 Scraped website → `data/rawdata.txt`")
    else:
        status_log.append("⏭️ Using existing `data/rawdata.txt`")

    # Load chunks only if extraction or FAISS needs to run
    chunks = None
    if not os.path.exists(GRAPH_JSON_FILE) or not vector_store_has_data():
        chunks = load_data()

    # 2. Extract JSON (with safe key handling to prevent KeyError)
    if not os.path.exists(GRAPH_JSON_FILE):
        all_entities, all_relations = [], []
        seen_e, seen_r = set(), set()
        for chunk in chunks:
            data = extract(ai, chunk)
            for e in data.get("entities", []):
                name = e.get("name")
                e_type = e.get("type", "Entity")
                if name and name not in seen_e:
                    seen_e.add(name)
                    all_entities.append({"name": name, "type": e_type})
            for r in data.get("relations", []):
                src = r.get("source")
                rel = r.get("relation") or r.get("relationship") or r.get("type")
                tgt = r.get("target")
                if src and rel and tgt:
                    key = (src, rel, tgt)
                    if key not in seen_r:
                        seen_r.add(key)
                        all_relations.append(
                            {"source": src, "relation": rel, "target": tgt}
                        )
        save_graph_json(all_entities, all_relations)
        status_log.append(
            f"🧠 Extracted {len(all_entities)} entities, {len(all_relations)} relations"
        )
    else:
        status_log.append("⏭️ Using existing `data/extracted_graph.json`")

    # 3. Neo4j Store
    try:
        if not graph_has_data(db):
            store_graph(db, GRAPH_JSON_FILE)
            status_log.append(f"💾 Stored graph data in Neo4j (`{NEO4J_DB}`)")
        else:
            status_log.append(f"⏭️ Neo4j (`{NEO4J_DB}`) already has data")
    except Exception as e:
        status_log.append(f"⚠️ Neo4j check skipped (connection issue): {e}")

    # 4. FAISS Store
    if not vector_store_has_data():
        build_and_save_vector_store(ai, chunks)
        status_log.append("💾 Built & saved FAISS vector index")
    else:
        status_log.append("⏭️ Using existing FAISS vector store")

    faiss_index, saved_chunks, bm25 = load_vector_and_bm25()
    return ai, db, faiss_index, saved_chunks, bm25, status_log


# ─────────────────────────────────────────────
# HYBRID RETRIEVAL FUNCTIONS
# ─────────────────────────────────────────────
def search_graph(ai, db, question):
    res = ai.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{
            "role": "user",
            "content": (
                "Extract key search terms (schemes, crops, districts, states,"
                " subsidies, machinery, officers) from this question as a JSON"
                f' object like {{"keywords": ["term1", "term2"]}}: "{question}"'
            ),
        }],
        temperature=0,
        response_format={"type": "json_object"},
    )
    try:
        keywords = json.loads(res.choices[0].message.content).get("keywords", [])
    except json.JSONDecodeError:
        keywords = [question]

    # Managed read transaction with automatic retry on SessionExpired
    def _fetch_entities(tx, kw_list):
        rows = []
        for kw in kw_list:
            result = tx.run(
                """
                MATCH (n:Entity) WHERE toLower(n.name) CONTAINS toLower($kw)
                OPTIONAL MATCH (n)-[r:RELATES]->(m)
                OPTIONAL MATCH (p)-[r2:RELATES]->(n)
                RETURN n.name AS entity, n.type AS type,
                       collect(DISTINCT {rel: r.type, target: m.name}) AS out,
                       collect(DISTINCT {rel: r2.type, source: p.name}) AS inc
                """,
                kw=kw,
            )
            for rec in result:
                rows.append(rec.data())
        return rows

    try:
        with db.session(database=NEO4J_DB) as s:
            records = s.execute_read(_fetch_entities, keywords)
    except Exception as e:
        return f"Neo4j temporarily unavailable (answering from FAISS + BM25): {e}"

    results = []
    seen_entities = set()
    for d in records:
        if d["entity"] in seen_entities:
            continue
        seen_entities.add(d["entity"])

        info = f"{d['entity']} ({d['type']})"
        for o in d["out"]:
            if o["target"]:
                info += f"\n  → {d['entity']} --{o['rel']}--> {o['target']}"
        for i in d["inc"]:
            if i["source"]:
                info += f"\n  ← {i['source']} --{i['rel']}--> {d['entity']}"
        results.append(info)

    return "\n\n".join(results) if results else "No matching graph facts."


def search_hybrid_chunks(ai, question, faiss_index, chunks, bm25, top_k=4):
    q_vec = get_embeddings(ai, [question])
    _, faiss_indices = faiss_index.search(q_vec, top_k)
    faiss_hits = [int(i) for i in faiss_indices[0] if i != -1]

    scores = bm25.get_scores(tokenize(question))
    bm25_hits = [int(i) for i in np.argsort(scores)[::-1][:top_k]]

    rrf_scores = {}
    k_rrf = 60
    for rank, idx in enumerate(faiss_hits):
        rrf_scores[idx] = rrf_scores.get(idx, 0) + 1 / (k_rrf + rank + 1)
    for rank, idx in enumerate(bm25_hits):
        rrf_scores[idx] = rrf_scores.get(idx, 0) + 1 / (k_rrf + rank + 1)

    ranked_indices = sorted(
        rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True
    )[:top_k]
    return "\n\n---\n\n".join(chunks[i] for i in ranked_indices)


def ask_hybrid(ai, db, faiss_index, chunks, bm25, question, top_k=4):
    graph_context = search_graph(ai, db, question)
    text_context = search_hybrid_chunks(
        ai, question, faiss_index, chunks, bm25, top_k=top_k
    )

    combined_context = (
        f"### Knowledge Graph Facts (Neo4j):\n{graph_context}\n\n"
        f"### Retrieved Document Chunks (FAISS + BM25):\n{text_context}"
    )

    res = ai.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a strict Agricultural Schemes assistant. Answer the"
                    " question using ONLY the provided Knowledge Graph facts and"
                    " Document Chunks. Include exact subsidy amounts, eligibility,"
                    " or contact officers when available. If the answer is not"
                    " present in the context, reply: 'I could not find this"
                    " information in the database.'"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Context:\n{combined_context}\n\nQuestion: {question}"
                ),
            },
        ],
        temperature=0,
    )
    return res.choices[0].message.content, graph_context, text_context


# ─────────────────────────────────────────────
# STREAMLIT UI
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Agriculture Schemes Hybrid RAG", page_icon="🌾", layout="wide"
)

st.title("🌾 Agriculture Schemes Hybrid RAG Chatbot")
st.caption(
    "Powered by **Neo4j Knowledge Graph** + **FAISS Vector Search** + **BM25"
    " Keyword Search**"
)

# Initialize pipeline once
ai, db, faiss_index, saved_chunks, bm25, status_log = init_pipeline()

# Sidebar controls & status
with st.sidebar:
    st.header("⚙️ Settings & Status")
    top_k = st.slider(
        "Top-K Chunks (FAISS + BM25)", min_value=2, max_value=8, value=4
    )
    show_sources = st.checkbox("Show retrieved context", value=True)

    st.divider()
    st.subheader("Pipeline Status")
    for line in status_log:
        st.write(line)

    st.divider()
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render existing chat messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and show_sources and "graph_ctx" in msg:
            with st.expander("🔍 View Retrieved Context (Neo4j + FAISS/BM25)"):
                st.markdown("**Knowledge Graph Facts (Neo4j)**")
                st.code(msg["graph_ctx"], language="text")
                st.markdown("**Document Chunks (FAISS + BM25)**")
                st.text(msg["text_ctx"])

# Chat input
if prompt := st.chat_input(
    "Ask about schemes, subsidies, districts, or officers..."
):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching Neo4j, FAISS, and BM25..."):
            answer, graph_ctx, text_ctx = ask_hybrid(
                ai, db, faiss_index, saved_chunks, bm25, prompt, top_k=top_k
            )
        st.markdown(answer)
        if show_sources:
            with st.expander("🔍 View Retrieved Context (Neo4j + FAISS/BM25)"):
                st.markdown("**Knowledge Graph Facts (Neo4j)**")
                st.code(graph_ctx, language="text")
                st.markdown("**Document Chunks (FAISS + BM25)**")
                st.text(text_ctx)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "graph_ctx": graph_ctx,
        "text_ctx": text_ctx,
    })