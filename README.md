# RAG Assignments 03 and 04

Complete Retrieval-Augmented Generation project for The University of Lahore.

Assignment 03 stores document chunks as vectors in Astra DB and retrieves the top 3 matches for a question. Assignment 04 adds Groq answer generation and a Flask chatbot that can be deployed on PythonAnywhere.

This project now uses Google Gemini embeddings for cloud-friendly deployment. The original MiniLM collection (`course_docs`) is preserved. Live retrieval uses a separate collection: `course_docs_gemini`.

## System flow

HTML page → Flask `/ask` API → Gemini query embedding → Astra DB top 3 chunks → Groq LLM (`openai/gpt-oss-120b`) → answer and sources on the page.

## Project layout

```
Assignment3&4/
  app.py                 Flask routes
  ingest.py              Load, chunk, embed, and store documents
  rag.py                 Retrieve chunks and generate answers
  embeddings.py          Gemini gemini-embedding-001 embeddings
  data/                  Three original text files
  templates/index.html   Chatbot frontend
  requirements.txt
  .env                   Private credentials
  .env.example
  .gitignore
  README.md
```

## Setup

1. Keep the original Astra DB collection `course_docs` from Assignment 03.
2. Create a second Astra collection named `course_docs_gemini` with:
   - own vectors
   - **768 dimensions**
   - **cosine** similarity
3. Create a Groq API key at [console.groq.com/keys](https://console.groq.com/keys).
4. Create a Gemini API key in Google AI Studio.
5. Put the credentials in `.env`:

```
ASTRA_DB_API_ENDPOINT=https://....apps.astra.datastax.com
ASTRA_DB_APPLICATION_TOKEN=AstraCS:...
GROQ_API_KEY=gsk_...
GEMINI_API_KEY=...
```

## Install

```
pip install -r requirements.txt
```

Cloud-friendly packages only: `flask`, `astrapy`, `groq`, `google-genai`, and `python-dotenv`.
PyTorch and `sentence-transformers` are not required.

## Embeddings

- Model: `gemini-embedding-001`
- Dimensions: `768`
- Document ingestion task: `RETRIEVAL_DOCUMENT`
- Query retrieval task: `RETRIEVAL_QUERY`
- Collection used by the live app: `course_docs_gemini`

## Run locally

Ingest documents into the Gemini collection:

```
python ingest.py
```

Test retrieval and generation:

```
python rag.py What attendance is required before the final examination?
```

Start the chatbot:

```
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000).

Suggested local tests:

- three document-related questions
- one unrelated question
- an empty question

## API

`POST /ask`

Request:

```json
{"question": "What are the library rules?"}
```

Response:

```json
{"answer": "...", "sources": ["library_rules.txt"]}
```

## PythonAnywhere deployment

1. Upload a ZIP of the project without `.env` and without `venv`.
2. Extract it in your home directory.
3. Create a virtualenv with Python 3.10 or newer and install `requirements.txt`.
4. Create a private `.env` on the server with Astra, Groq, and Gemini credentials.
5. Add a Manual configuration web app.
6. Set Source code to `/home/USERNAME/rag-assignment` and Virtualenv to `/home/USERNAME/.virtualenvs/rag-env`.
7. Use this WSGI file, replacing `USERNAME`:

```python
import sys
from dotenv import load_dotenv

path = "/home/USERNAME/rag-assignment"
sys.path.insert(0, path)
load_dotenv(path + "/.env")
from app import app as application
```

8. Reload the web app and open `https://USERNAME.pythonanywhere.com`.

## Notes

- Answers are generated only from retrieved context with Groq.
- The original MiniLM collection `course_docs` is left unchanged.
- Never put real API keys in the submission ZIP or public GitHub commits.
