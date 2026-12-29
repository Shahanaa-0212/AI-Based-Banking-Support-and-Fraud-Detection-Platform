
import os
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

PROJECT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_DIR / ".env")

MODEL_NAME = "openai/gpt-oss-20b"


def generate_response(query, retrieved_documents):
    if not retrieved_documents:
        return (
            "I could not find relevant information in the available "
            "banking policy documents. Please contact your bank "
            "through its verified official support channels."
        )

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("Groq API key not found.")

    client = Groq(api_key=api_key)

    context = "\n\n".join(
        [
            f"Chunk ID: {doc['chunk_id']}\n"
            f"Source: {doc['source']}\n"
            f"Content:\n{doc['text']}"
            for doc in retrieved_documents
        ]
    )

    prompt = f"""
You are a banking support assistant for a demonstration project.

Answer the customer's question using only the supplied policy
excerpts.

STRICT REQUIREMENTS:

1. Use only facts explicitly stated in the supplied excerpts.
2. Do not invent procedures, recommendations, timelines,
   contact details, amounts or eligibility conditions.
3. Preserve the exact meaning of every policy condition.
4. Never treat 72 hours and 3 working days as equivalent.
5. Apply high-risk procedures only to cases classified as
   high-risk by the bank.
6. The ₹5 lakh threshold is a SAR filing condition, not a
   definition of a high-risk case.
7. Do not assume that a transaction is high-risk.
8. Do not claim that the bank has completed any action.
9. If the answer is not supported by the excerpts, clearly
   state that the available documents do not specify it.
10. Keep the response concise and easy to understand.
11. Do not generate a disclaimer or source list. These will
    be added by the application.

POLICY EXCERPTS:

{context}

CUSTOMER QUESTION:

{query}

Provide only the answer supported by the supplied excerpts.
"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.1,
        max_completion_tokens=1500
    )

    choice = response.choices[0]
    generated_answer = choice.message.content or ""

    if not generated_answer.strip():
        generated_answer = (
            "I could not generate a reliable answer from the "
            "available policy excerpts."
        )

    source_references = "\n\nSources used:\n" + "\n".join(
        [
            f"- {doc['chunk_id']} — {doc['source']}"
            for doc in retrieved_documents
        ]
    )

    disclaimer = (
        "\n\nNote: This response is based on synthetic policy "
        "documents created for a demonstration project. "
        "It is not verified official banking or regulatory guidance."
    )

    if choice.finish_reason == "length":
        generated_answer += (
            "\n\nWarning: This response may be incomplete."
        )

    return generated_answer.strip() + source_references + disclaimer
