# RAG-Based Document Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers questions about PDF documents. It splits the document into smaller chunks, creates embeddings using Hugging Face Sentence Transformers, stores them in ChromaDB, retrieves relevant information, and uses Google Gemini to generate answers based on the retrieved context.

## Features

- Load PDF documents.
- Split documents into smaller, overlapping chunks.
- Generate vector embeddings using Hugging Face.
- Store embeddings in ChromaDB.
- Retrieve relevant document information based on user questions.
- Generate contextual answers using Google Gemini.
- Return source document metadata with answers.

## Technologies Used

- Python
- LangChain
- Hugging Face Sentence Transformers
- ChromaDB
- Google Gemini API

## RAG Architecture / Workflow

1. **Document Loading:** Load a PDF document.
2. **Text Splitting:** Divide the extracted text into smaller chunks.
3. **Embedding Generation:** Convert text chunks into vector embeddings.
4. **Vector Storage:** Store embeddings and document text in ChromaDB.
5. **Retrieval:** Retrieve the most relevant chunks based on the user's question.
6. **Answer Generation:** Send the retrieved context and question to Google Gemini.
7. **Response:** Generate an answer grounded in the retrieved document content.

## Project Structure

```text
RAG-Based-Document-Chatbot/
│
├── rag_chatbot.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/RahulBolishetti07/RAG-Based-Document-Chatbot.git
cd RAG-Based-Document-Chatbot
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Gemini API Key

Set your Gemini API key as an environment variable.

**Windows PowerShell:**

```powershell
$env:GEMINI_API_KEY="your-gemini-api-key"
```

**macOS/Linux:**

```bash
export GEMINI_API_KEY="your-gemini-api-key"
```

Never upload your actual API key to GitHub.

## Run the Application

Place your PDF document on your computer and execute:

```bash
python rag_chatbot.py path/to/your.pdf
```

Replace `path/to/your.pdf` with your actual PDF file path.

Ask questions about the document in the terminal. Type `exit` to stop the chatbot.

## Configuration

| Parameter | Value |
|---|---|
| Embedding Model | all-mpnet-base-v2 |
| Vector Database | ChromaDB |
| Collection Name | rag_document_collection |
| Retrieval Count | 2 |
| Chunk Size | 1000 |
| Chunk Overlap | 200 |

## Security

- Keep your Gemini API key private.
- Never commit your `.env` file.
- Use `.env.example` as a template for environment variables.

## Future Improvements

- Support multiple PDF documents.
- Develop a web-based chatbot interface.
- Add conversation history.
- Improve retrieval accuracy.
- Add document upload functionality.

## Author

**Rahul Bolishetti**

GitHub: [RahulBolishetti07](https://github.com/RahulBolishetti07)

LinkedIn: [Rahul Bolishetti](https://www.linkedin.com/in/rahul-bolishetti-a085ab363/)
