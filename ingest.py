"""Load sample text files, embed them, and store the chunks in Astra DB."""

from pathlib import Path

from astrapy import DataAPIClient
from dotenv import load_dotenv

from embeddings import TASK_DOCUMENT, embed_texts, require_env

CHUNK_WORDS = 150
OVERLAP_WORDS = 20
DATA_DIR = Path(__file__).resolve().parent / "data"
# Keep the original MiniLM collection (course_docs) untouched.
COLLECTION_NAME = "course_docs_gemini"


def chunk_text(text, chunk_words=CHUNK_WORDS, overlap_words=OVERLAP_WORDS):
    """Split text into chunks of about 150 words, overlapping by 20 words."""
    words = text.split()
    if not words:
        return []

    step = chunk_words - overlap_words
    chunks = []
    start = 0
    while start < len(words):
        piece = words[start : start + chunk_words]
        chunks.append(" ".join(piece))
        if start + chunk_words >= len(words):
            break
        start += step
    return chunks


def load_documents(data_dir):
    files = sorted(data_dir.glob("*.txt"))
    if len(files) < 3:
        raise RuntimeError(
            f"Expected at least 3 text files in {data_dir}, found {len(files)}."
        )
    documents = []
    for path in files:
        documents.append((path.name, path.read_text(encoding="utf-8")))
    return documents


def connect_collection():
    load_dotenv()
    token = require_env("ASTRA_DB_APPLICATION_TOKEN")
    endpoint = require_env("ASTRA_DB_API_ENDPOINT")
    client = DataAPIClient(token)
    database = client.get_database(endpoint)
    return database.get_collection(COLLECTION_NAME)


def store_chunks(collection, source_name, chunks, vectors):
    """Replace chunks for this file so a second run does not create duplicates."""
    new_ids = []
    for index, (chunk, vector) in enumerate(zip(chunks, vectors)):
        document_id = f"{source_name}::chunk-{index}"
        new_ids.append(document_id)
        collection.find_one_and_replace(
            {"_id": document_id},
            {
                "_id": document_id,
                "text": chunk,
                "source": source_name,
                "$vector": vector,
            },
            upsert=True,
        )

    for existing in collection.find({"source": source_name}, projection={"_id": True}):
        if existing["_id"] not in new_ids:
            collection.delete_one({"_id": existing["_id"]})


def main():
    load_dotenv()
    collection = connect_collection()
    documents = load_documents(DATA_DIR)

    total = 0
    for source_name, text in documents:
        chunks = chunk_text(text)
        print(f"{source_name}: {len(text.split())} words, {len(chunks)} chunks")
        vectors = embed_texts(chunks, task_type=TASK_DOCUMENT)
        store_chunks(collection, source_name, chunks, vectors)
        total += len(chunks)
        print(f"Stored {len(chunks)} chunks from {source_name}")

    print(f"Finished. {total} chunks are in the '{COLLECTION_NAME}' collection.")


if __name__ == "__main__":
    main()
