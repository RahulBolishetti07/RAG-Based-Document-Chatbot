# RAG-Based Document Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that loads a PDF, splits it into
smaller chunks, creates embeddings with a Hugging Face Sentence Transformers
model, stores the chunks in ChromaDB, retrieves relevant chunks, and asks
Google Gemini to generate an answer grounded in the retrieved context.

## Technologies

- Python
- LangChain
- Hugging Face Sentence Transformers (`all-mpnet-base-v2`)
- ChromaDB
- Google Gemini

## How it works

1. Load a PDF document.
2. Split its text into overlapping chunks.
3. Generate vector embeddings for the chunks.
4. Store the vectors and document text in ChromaDB.
5. Retrieve the most relevant chunks for a user question.
6. Pass the question and retrieved context to Gemini.
7. Return the answer and source document metadata.

## Setup

```bash
git clone <your-repository-url>
cd RAG-Based-Document-Chatbot
pip install -r requirements.txt
```

Set your Gemini API key as an environment variable:

**Windows PowerShell**
```powershell
$env:GEMINI_API_KEY="your-gemini-api-key"
```

**macOS/Linux**
```bash
export GEMINI_API_KEY="your-gemini-api-key"
```

Never commit your real API key to GitHub.

## Run

Place a PDF on your computer, then run:

```bash
python rag_chatbot.py path/to/your.pdf
```

Ask questions in the terminal. Type `exit` to stop.

## Configuration

The current example uses:
- Embedding model: `sentence-transformers/all-mpnet-base-v2`
- ChromaDB collection: `rag_document_collection`
- Vector store directory: `./chroma_langchain_db`
- Retrieval count: `k=2`
- Chunk size: 1000 characters
- Chunk overlap: 200 characters

You can adjust these settings in `rag_chatbot.py`.

## Notes

- The PDF loader is an example document-loading path. If your Colab notebook
  used a different loader or source, adapt `load_and_split_pdf()` accordingly.
- The Gemini model identifier in this project follows the model name from the
  supplied notebook. If that model identifier is unavailable in your account
  or SDK version, replace it with a currently supported Gemini model.
- The chatbot can only answer from the chunks retrieved from the indexed PDF;
  retrieval quality depends on document quality, chunking, and the embedding model.
