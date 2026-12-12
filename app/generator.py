"""Step 4: retrieve chunks -> ask Groq LLM -> answer with citations.

Test: python -m app.generator "your question"
Needs a .env file with: GROQ_API_KEY=your_key
"""
import os
import sys

from dotenv import load_dotenv
from groq import Groq

from app import config
from app.retriever import Retriever

load_dotenv()

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions using ONLY the context provided.\n"
    "Rules:\n"
    "- If the answer is not in the context, say: \"I don't know based on the provided documents.\"\n"
    "- Cite the sources you used as [1], [2] etc., matching the numbers in the context.\n"
    "- Keep the answer clear and short."
)


def build_context(chunks):
    parts = []
    for i, c in enumerate(chunks, start=1):
        parts.append(f"[{i}] (source: {c['source']}, page {c['page']})\n{c['text']}")
    return "\n\n".join(parts)


class RAG:
    def __init__(self, use_reranker=True):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY not found. Create a .env file with GROQ_API_KEY=your_key")
        self.client = Groq(api_key=api_key)
        self.retriever = Retriever(use_reranker=use_reranker)

    def ask(self, question):
        chunks = self.retriever.retrieve(question)
        if not chunks:
            return {
                "answer": "No documents are indexed yet. Please upload a document first.",
                "sources": [],
            }
        context = build_context(chunks)

        response = self.client.chat.completions.create(
            model=config.GROQ_MODEL,
            temperature=0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
        )
        return {
            "answer": response.choices[0].message.content,
            "sources": [
                {"source": c["source"], "page": c["page"], "score": c["score"], "score_type": c["score_type"]}
                for c in chunks
            ],
        }


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What is self-attention?"
    result = RAG().ask(question)
    print("\nANSWER:\n" + result["answer"])
    print("\nSOURCES:")
    for i, s in enumerate(result["sources"], start=1):
        print(f"[{i}] {s['source']} p{s['page']} (score {s['score']:.3f})")
