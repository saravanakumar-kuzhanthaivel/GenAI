import os
import requests
import streamlit as st

API_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
REQUEST_TIMEOUT = 180

st.set_page_config(
    page_title="Document RAG Assistant",
    page_icon="📚",
    layout="wide",
)

st.title("📚 Document RAG Assistant")
st.caption("Ask questions about your PDF, DOCX and TXT documents.")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "provider" not in st.session_state:
    st.session_state.provider = "ollama"

with st.sidebar:
    st.header("Settings")
    provider_label = st.selectbox(
        "LLM provider",
        ["Ollama (Local)", "OpenAI API"],
        index=0 if st.session_state.provider == "ollama" else 1,
    )
    st.session_state.provider = (
        "ollama" if provider_label == "Ollama (Local)" else "openai"
    )

    st.divider()
    st.subheader("Upload documents")
    uploaded_files = st.file_uploader(
        "Choose PDF, DOCX or TXT files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )
    if st.button("Upload and index", disabled=not uploaded_files, use_container_width=True):
        multipart = [
            ("files", (file.name, file.getvalue(), file.type or "application/octet-stream"))
            for file in uploaded_files
        ]
        try:
            with st.spinner("Processing documents and updating FAISS..."):
                response = requests.post(
                    f"{API_URL}/api/documents/upload",
                    files=multipart,
                    timeout=REQUEST_TIMEOUT,
                )
            if response.ok:
                st.success("Documents indexed successfully.")
                for item in response.json().get("results", []):
                    st.write(
                        f"{item['filename']}: {item['chunks_indexed']} chunks "
                        f"(total vectors: {item['total_vectors']})"
                    )
            else:
                st.error(response.text)
        except requests.RequestException as exc:
            st.error(f"Backend connection failed: {exc}")

    st.divider()
    st.subheader("Indexed documents")
    try:
        response = requests.get(f"{API_URL}/api/documents", timeout=15)
        if response.ok:
            docs = response.json().get("documents", [])
            if not docs:
                st.info("No documents indexed yet.")
            for doc in docs:
                with st.expander(doc["filename"]):
                    st.write(f"Chunks: {doc['chunks']}")
                    if doc["pages"]:
                        st.write(f"Pages: {', '.join(map(str, doc['pages']))}")
                    if st.button("Delete document", key=f"delete_{doc['document_id']}"):
                        delete_response = requests.delete(
                            f"{API_URL}/api/documents/{doc['document_id']}",
                            timeout=REQUEST_TIMEOUT,
                        )
                        if delete_response.ok:
                            st.success("Document deleted.")
                            st.rerun()
                        else:
                            st.error(delete_response.text)
        else:
            st.warning("Could not retrieve document list.")
    except requests.RequestException:
        st.warning("Backend is not reachable.")

    if st.button("Clear this chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                for source in message["sources"]:
                    pages = source.get("pages") or []
                    page_text = ", ".join(map(str, pages)) if pages else "Not available"
                    st.write(f"**{source['filename']}** — Pages: {page_text}")

question = st.chat_input("Ask a question about your documents...")
if question:
    history_for_api = [
        {"role": message["role"], "content": message["content"]}
        for message in st.session_state.messages
    ]
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents and generating an answer..."):
                response = requests.post(
                    f"{API_URL}/api/chat",
                    json={
                        "question": question,
                        "provider": st.session_state.provider,
                        "history": history_for_api,
                    },
                    timeout=REQUEST_TIMEOUT,
                )

            if response.ok:
                data = response.json()
                st.markdown(data["answer"])
                sources = data.get("sources", [])
                if sources:
                    with st.expander("Sources"):
                        for source in sources:
                            pages = source.get("pages") or []
                            page_text = ", ".join(map(str, pages)) if pages else "Not available"
                            st.write(f"**{source['filename']}** — Pages: {page_text}")
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": data["answer"],
                    "sources": sources,
                })
            else:
                error_text = response.json().get("detail", response.text)
                st.error(error_text)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"Error: {error_text}",
                })
        except requests.RequestException as exc:
            error_text = f"Backend connection failed: {exc}"
            st.error(error_text)
            st.session_state.messages.append({
                "role": "assistant",
                "content": error_text,
            })
