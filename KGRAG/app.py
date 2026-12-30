import os, json
import streamlit as st
from openai import OpenAI
from neo4j import GraphDatabase
from dotenv import load_dotenv
import requests
from bs4 import BeautifulSoup
from pathlib import Path

GENAI_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(GENAI_ROOT / ".env")

st.set_page_config(page_title="TN Schemes GraphRAG Chatbot", page_icon="💡")

# ─────────────────────────────────────────────
# INIT CLIENTS (cached across reruns)
# ─────────────────────────────────────────────
@st.cache_resource
def init_clients():
    ai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    db_driver = GraphDatabase.driver(
        os.getenv("NEO4J_URI"),
        auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD")),
    )
    return ai_client, db_driver

ai, db = init_clients()

# ─────────────────────────────────────────────
# STEP 1: Load Document
# ─────────────────────────────────────────────
def load_faq():
    url = "https://www.tn.gov.in/scheme_list.php?dep_id=Mg=="

    response = requests.get(url, timeout=30)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    website_text = soup.get_text("\n", strip=True)

    chunks = [c.strip() for c in website_text.split("\n") if c.strip()]

    print(f"🌐 Loaded {len(chunks)} chunks directly from Tamil Nadu Government website")

    return chunks
    with open(path) as f:
        text = f.read()
    # Split into chunks by Q&A pairs
    chunks = [c.strip() for c in text.split("\n\n") if c.strip()]
    print(f"📄 Loaded {len(chunks)} chunks")
    return chunks

# ─────────────────────────────────────────────
# STEP 2: Extract Entities & Relations (LLM)
# ─────────────────────────────────────────────
def extract(chunk):
    prompt = f"""Extract entities and relations from this text.
Return ONLY valid JSON like:
{{"entities": [{{"name": "AI", "type": "CONCEPT"}}], "relations": [{{"source": "ML", "relation": "SUBSET_OF", "target": "AI"}}]}}

Text: {chunk}"""

    res = ai.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    text = res.choices[0].message.content.strip()
    # Clean markdown code blocks
    if "```" in text:
        text = text.split("```")[1].removeprefix("json").strip()
    try:
        return json.loads(text)
    except:
        return {"entities": [], "relations": []}

# ─────────────────────────────────────────────
# STEP 3: Store in Neo4j
# ─────────────────────────────────────────────
def store(entities, relations):
    with db.session() as s:
        s.run("MATCH (n) DETACH DELETE n")  # Clear old data
        for e in entities:
            s.run("MERGE (n:Entity {name: $name}) SET n.type = $type", name=e["name"], type=e["type"])
        for r in relations:
            s.run("""
                MATCH (a:Entity {name: $src}), (b:Entity {name: $tgt})
                MERGE (a)-[:RELATES {type: $rel}]->(b)
            """, src=r["source"], rel=r["relation"], tgt=r["target"])
    print(f"💾 Stored {len(entities)} entities, {len(relations)} relations")

def get_node_count():
    with db.session() as s:
        return s.run("MATCH (n:Entity) RETURN count(n) AS count").single()["count"]

def build_graph():
    chunks = load_faq()
    all_entities, all_relations = [], []
    seen_e, seen_r = set(), set()

    progress = st.progress(0, text="🧠 Extracting entities & relations...")
    for i, chunk in enumerate(chunks):
        data = extract(chunk)
        for e in data["entities"]:
            if e["name"] not in seen_e:
                seen_e.add(e["name"])
                all_entities.append(e)
        for r in data["relations"]:
            key = (r["source"], r["relation"], r["target"])
            if key not in seen_r:
                seen_r.add(key)
                all_relations.append(r)
        progress.progress((i + 1) / len(chunks), text=f"🧠 Extracting chunk {i+1}/{len(chunks)}...")

    store(all_entities, all_relations)
    progress.empty()
    return len(all_entities), len(all_relations)

# ─────────────────────────────────────────────
# STEP 4: Query (RAG)
# ─────────────────────────────────────────────
def search_graph(question):
    # Ask LLM to extract keywords
    res = ai.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": f'Extract keywords from this question as a JSON array: "{question}"'}],
        temperature=0
    )
    text = res.choices[0].message.content.strip()
    if "```" in text:
        text = text.split("```")[1].removeprefix("json").strip()
    keywords = json.loads(text)

    # Search Neo4j for matching entities + their connections
    results = []
    with db.session() as s:
        for kw in keywords:
            records = s.run("""
                MATCH (n:Entity) WHERE toLower(n.name) CONTAINS toLower($kw)
                OPTIONAL MATCH (n)-[r:RELATES]->(m)
                OPTIONAL MATCH (p)-[r2:RELATES]->(n)
                RETURN n.name AS entity, n.type AS type,
                       collect(DISTINCT {rel: r.type, target: m.name}) AS out,
                       collect(DISTINCT {rel: r2.type, source: p.name}) AS inc
            """, kw=kw)
            for rec in records:
                d = rec.data()
                info = f"{d['entity']} ({d['type']})"
                for o in d['out']:
                    if o['target']: info += f"\n  → {d['entity']} --{o['rel']}--> {o['target']}"
                for i in d['inc']:
                    if i['source']: info += f"\n  ← {i['source']} --{i['rel']}--> {d['entity']}"
                results.append(info)
    return "\n\n".join(results) if results else "No info found."

def ask(question):
    context = search_graph(question)
    res = ai.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Answer based ONLY on this Knowledge Graph context. Be concise."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
        ],
        temperature=0.3
    )
    return res.choices[0].message.content

# ─────────────────────────────────────────────
# STREAMLIT UI
# ─────────────────────────────────────────────
st.title("💡 TN Government Schemes Chatbot")

# Check Neo4j and build only if empty
node_count = get_node_count()
if node_count == 0:
    st.info("🚀 No data found in Neo4j. Building Knowledge Graph...")
    e_count, r_count = build_graph()
    st.success(f"✅ Knowledge Graph ready! Stored {e_count} entities, {r_count} relations.")
    node_count = e_count

# Sidebar controls
with st.sidebar:
    st.header("Knowledge Graph")
    st.metric("Entities in Neo4j", node_count)
    if st.button("🔄 Rebuild Knowledge Graph"):
        with st.spinner("Rebuilding from website..."):
            e_count, r_count = build_graph()
            st.success(f"Stored {e_count} entities, {r_count} relations.")
            st.rerun()

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
if q := st.chat_input("Ask anything about Tamil Nadu Government schemes..."):
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)

    with st.chat_message("assistant"):
        with st.spinner("Searching Knowledge Graph..."):
            answer = ask(q)
        st.markdown(f"💡 {answer}")

    st.session_state.messages.append({"role": "assistant", "content": f"💡 {answer}"})