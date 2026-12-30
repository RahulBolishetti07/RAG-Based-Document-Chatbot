"""
RAG-Based Document Chatbot
Stack: LangChain, Hugging Face Sentence Transformers, ChromaDB, Google Gemini

Run:
    pip install -r requirements.txt
    export GEMINI_API_KEY="your-key"  # macOS/Linux
    set GEMINI_API_KEY=your-key       # Windows CMD
    python rag_chatbot.py path/to/your.pdf
"""

import os
import sys
from pathlib import Path

from langchain.chat_models import init_chat_model
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


PERSIST_DIRECTORY = "./chroma_langchain_db"
COLLECTION_NAME = "rag_document_collection"
EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
GEMINI_MODEL = "google_genai:gemini-3.5-flash-lite"


def load_and_split_pdf(pdf_path: str):
    """Load a PDF and split it into smaller document chunks."""
    if not Path(pdf_path).is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages = PyPDFLoader(pdf_path).load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    all_splits = splitter.split_documents(pages)

    if not all_splits:
        raise ValueError("No text was extracted from the PDF.")

    return all_splits


def create_vector_store(all_splits):
    """Create embeddings and store document chunks in ChromaDB."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=PERSIST_DIRECTORY,
    )

    # Add only when the collection is empty to avoid duplicate ingestion on reruns.
    existing = vector_store.get(limit=1)
    if not existing.get("ids"):
        vector_store.add_documents(documents=all_splits)

    return vector_store


def retrieve_context(vector_store, query: str, k: int = 2):
    """Retrieve the k most relevant chunks and join their text."""
    source_docs = vector_store.similarity_search(query, k=k)
    context = "\n\n".join(doc.page_content for doc in source_docs)
    return context, source_docs


def create_chat_model():
    """Initialize Gemini using an environment variable."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY is missing. Set it as an environment variable."
        )

    return init_chat_model(
        GEMINI_MODEL,
        model_provider="google_genai",
        api_key=api_key,
    )


def docu_chat(user_query: str, vector_store, model, k: int = 2):
    """Answer a question using only the retrieved document context."""
    context, source_docs = retrieve_context(vector_store, user_query, k=k)

    if not context.strip():
        return {
            "answer": "I could not find relevant information in the uploaded document.",
            "source_documents": source_docs,
            "context_used": context,
        }

    system_message = (
        "You are a helpful document question-answering chatbot. "
        "Answer using only the context below. If the context does not contain "
        "the answer, say that you cannot find the answer in the document. "
        "Do not make up information.\n\n"
        f"Context:\n{context}"
    )

    messages = [
        ("system", system_message),
        ("human", user_query),
    ]
    response = model.invoke(messages)

    return {
        "answer": response.content,
        "source_documents": source_docs,
        "context_used": context,
    }


def main():
    if len(sys.argv) < 2:
        print("Usage: python rag_chatbot.py path/to/your.pdf")
        raise SystemExit(1)

    pdf_path = sys.argv[1]
    all_splits = load_and_split_pdf(pdf_path)

    print(f"Loaded and split PDF into {len(all_splits)} chunks.")
    vector_store = create_vector_store(all_splits)
    model = create_chat_model()

    print("\nDocument chatbot is ready. Type 'exit' to stop.")
    while True:
        user_query = input("\nYou: ").strip()
        if user_query.lower() in {"exit", "quit"}:
            break
        if not user_query:
            continue

        result = docu_chat(user_query, vector_store, model)
        print("\nAssistant:", result["answer"])
        print("\nSources:")
        for i, doc in enumerate(result["source_documents"], start=1):
            page = doc.metadata.get("page")
            page_text = f", page {page + 1}" if isinstance(page, int) else ""
            print(f"- Source {i}{page_text}: {doc.metadata.get('source', 'Document')}")

if __name__ == "__main__":
    main()
