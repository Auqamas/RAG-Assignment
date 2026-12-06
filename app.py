"""Flask web app for the Assignment 04 RAG chatbot."""

from flask import Flask, jsonify, render_template, request

from rag import answer_question

app = Flask(__name__)


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/ask")
def ask():
    payload = request.get_json(silent=True) or {}
    question = (payload.get("question") or "").strip()

    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    try:
        result = answer_question(question)
        chunks = []
        for chunk in result.get("chunks", []):
            chunks.append(
                {
                    "text": chunk.get("text", ""),
                    "source": chunk.get("source", "unknown"),
                    "similarity": chunk.get("similarity"),
                }
            )
        return jsonify(
            {
                "answer": result["answer"],
                "sources": result["sources"],
                "chunks": chunks,
            }
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
