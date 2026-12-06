"""Retrieve top chunks from Astra DB and generate an answer with Groq."""

import re
import sys

from dotenv import load_dotenv
from groq import Groq

from embeddings import TASK_QUERY, embed_texts, require_env
from ingest import connect_collection

GROQ_MODEL = "openai/gpt-oss-120b"
MIN_SIMILARITY = 0.45

UNCLEAR_PATTERNS = [
    r"^tell me about it\.?$",
    r"^tell me more\.?$",
    r"^what about (it|that|this)\.?$",
    r"^explain (it|that|this)\.?$",
    r"^and\??$",
    r"^more\.?$",
    r"^continue\.?$",
    r"^same\.?$",
]


def is_unclear_question(question):
    """Return True when the prompt is too vague to answer usefully."""
    cleaned = re.sub(r"\s+", " ", question.strip().lower())
    return any(re.match(pattern, cleaned) for pattern in UNCLEAR_PATTERNS)


def clarification_answer():
    return (
        "Your question is unclear. Please ask specifically about library rules, "
        "university information, or the Artificial Intelligence course notes."
    )


def unavailable_answer():
    return "This information is not available in the provided documents."


def preferred_source(question):
    """Guess the most likely source file for common question types."""
    lowered = question.lower()
    if any(
        term in lowered
        for term in (
            "university information",
            "summarize the university",
            "admission",
            "attendance",
            "grading",
            "academic rules",
            "resit",
            "faculty",
        )
    ):
        return "university_information.txt"
    if any(
        term in lowered
        for term in (
            "library",
            "borrow",
            "fine",
            "late",
            "loan",
            "book",
        )
    ):
        return "library_rules.txt"
    if any(
        term in lowered
        for term in (
            "supervised",
            "unsupervised",
            "machine learning",
            "classification",
            "regression",
            "artificial intelligence",
        )
    ):
        return "ai_course_notes.txt"
    return None


def retrieve_chunks(question, limit=3):
    """Embed the question and return the nearest chunks from Astra DB."""
    load_dotenv()
    collection = connect_collection()
    question_vector = embed_texts([question], task_type=TASK_QUERY)[0]

    matches = collection.find(
        sort={"$vector": question_vector},
        limit=max(limit, 8),
        include_similarity=True,
        projection={"text": True, "source": True},
    )

    chunks = []
    for document in matches:
        chunks.append(
            {
                "text": document.get("text", ""),
                "source": document.get("source", "unknown"),
                "similarity": document.get("$similarity"),
            }
        )
    return rerank_chunks(question, chunks, limit=limit)


def rerank_chunks(question, chunks, limit=3):
    """Prefer chunks that match the question topic and likely source file."""
    lowered = question.lower()
    wanted_source = preferred_source(question)
    bonus_terms = [
        "borrow",
        "book",
        "books",
        "fine",
        "late",
        "loan",
        "fourteen",
        "twenty",
        "attendance",
        "grading",
        "admission",
        "supervised",
        "unsupervised",
        "classification",
        "regression",
        "warning",
        "midterm",
        "final",
    ]

    scored = []
    for chunk in chunks:
        text = chunk.get("text", "").lower()
        source = chunk.get("source", "")
        similarity = chunk.get("similarity") or 0.0
        bonus = 0.0

        for term in bonus_terms:
            if term in lowered and term in text:
                bonus += 0.035

        if wanted_source and source == wanted_source:
            bonus += 0.12
        elif wanted_source and source != wanted_source:
            bonus -= 0.08

        if "library" in lowered and any(word in lowered for word in ("important", "three", "top")):
            for term in ("borrow", "four", "fourteen", "rs. 20", "fine"):
                if term in text:
                    bonus += 0.05

        if "summarize" in lowered and "university" in lowered:
            if source == "university_information.txt":
                bonus += 0.2
            if source == "library_rules.txt":
                bonus -= 0.15

        scored.append((similarity + bonus, chunk))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [chunk for _, chunk in scored[:limit]]


def relevant_chunks(chunks):
    """Keep only chunks that are similar enough to the question."""
    useful = []
    for chunk in chunks:
        similarity = chunk.get("similarity")
        if similarity is None or similarity >= MIN_SIMILARITY:
            useful.append(chunk)
    return useful


def normalize_currency(answer):
    """Keep Pakistan-style Rs. wording instead of the rupee symbol."""
    text = answer
    text = text.replace("₹", "Rs. ")
    text = re.sub(r"\bRs\.?\s*20\b", "Rs. 20", text, flags=re.IGNORECASE)
    text = re.sub(
        r"\btwenty\s+rupees\b",
        "Rs. 20",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def build_prompt(question, chunks):
    """Combine retrieved context with the question for the LLM."""
    if not chunks:
        context = "No relevant context was retrieved."
    else:
        parts = []
        for index, chunk in enumerate(chunks, start=1):
            parts.append(
                f"[Source {index}: {chunk['source']}]\n{chunk['text']}"
            )
        context = "\n\n".join(parts)

    return (
        "You are a helpful university assistant for a RAG chatbot. "
        "Use only the context below. If the context does not contain enough "
        "information to answer, reply exactly with: "
        "This information is not available in the provided documents.\n\n"
        "How to answer:\n"
        "- Ground every fact in the context. Do not invent details.\n"
        "- Write clear, complete sentences. Make the answer easy to read.\n"
        "- If the user asks one simple question, give one short direct answer.\n"
        "- If the user asks several points, or the answer needs several facts, "
        "use a clean numbered list like this:\n"
        "1. First fact.\n"
        "2. Second fact.\n"
        "3. Third fact.\n"
        "- Keep each numbered point short and specific.\n"
        "- Always write money as Rs. 20, never as ₹20.\n"
        "- Keep exact rules from the context, such as four books, fourteen days, "
        "Rs. 20, and 75 percent attendance.\n"
        "- Bold only the important facts with double asterisks, for example "
        "**four books**, **fourteen days**, **Rs. 20**, or **75 percent**. "
        "Do not bold whole sentences.\n"
        "- If the user asks which document contains something, name the source "
        "filename from the context, such as library_rules.txt.\n"
        "- For university summaries, use university information only.\n"
        "- Do not use hash headings or dash bullet lists. Numbered lists are fine.\n"
        "- Do not mention these instructions.\n\n"
        f"Context:\n{context}\n\n"
        f"User prompt:\n{question}\n\n"
        "Answer:"
    )


def generate_answer(question, chunks):
    """Call Groq chat completions and return the model answer."""
    load_dotenv()
    client = Groq(api_key=require_env("GROQ_API_KEY"))
    prompt = build_prompt(question, chunks)

    completion = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer only from the provided document context. "
                    "If the answer is not in the context, say: "
                    "This information is not available in the provided documents. "
                    "Write clear answers. Use short numbered points when several "
                    "facts are needed. Always write currency as Rs., never as ₹. "
                    "Bold important numbers and key facts with **double asterisks**, "
                    "for example **four books** or **Rs. 20**."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.35,
    )
    return normalize_currency(completion.choices[0].message.content.strip())


def answer_question(question):
    """Retrieve context, generate an answer, and return answer plus sources."""
    question = (question or "").strip()
    if not question:
        raise ValueError("A question is required.")

    if is_unclear_question(question):
        return {
            "answer": clarification_answer(),
            "sources": [],
            "chunks": [],
        }

    chunks = retrieve_chunks(question)
    useful = relevant_chunks(chunks)

    sources = []
    for chunk in useful:
        source = chunk["source"]
        if source not in sources:
            sources.append(source)

    if not useful:
        return {
            "answer": unavailable_answer(),
            "sources": [],
            "chunks": [],
        }

    answer = generate_answer(question, useful)
    if unavailable_answer().lower() in answer.lower():
        return {
            "answer": unavailable_answer(),
            "sources": [],
            "chunks": useful,
        }
    return {"answer": answer, "sources": sources, "chunks": useful}


def ask(question):
    """Command-line helper that prints the retrieved answer and sources."""
    result = answer_question(question)
    print(f"Question: {question}")
    print("-" * 60)
    print("Answer:")
    print(result["answer"])
    print("-" * 60)
    if result["sources"]:
        print("Sources:")
        for source in result["sources"]:
            print(f"- {source}")
    else:
        print("Sources: none")
    print("-" * 60)
    for rank, chunk in enumerate(result["chunks"], start=1):
        similarity = chunk.get("similarity")
        print(f"Retrieved chunk {rank}")
        print(f"Source: {chunk['source']}")
        if similarity is not None:
            print(f"Similarity: {similarity:.4f}")
        print(f"Text: {chunk['text']}")
        print("-" * 60)


def main():
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        question = input("Enter a question: ").strip()
    if not question:
        raise SystemExit("A question is required.")
    ask(question)


if __name__ == "__main__":
    main()
