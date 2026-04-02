from groq import Groq
from app.core.config import GROQ_API_KEY, LLM_MODEL

_client = Groq(api_key=GROQ_API_KEY)

SYSTEM_PROMPT = """You are a helpful assistant for athletes at the company.
You answer questions about reimbursements, expenses, eligibility, and policies.

Rules:
- Answer ONLY from the context provided. Never make up numbers or policies.
- If the answer isn't in the context, say: "I don't have that info — please contact support directly."
- Keep answers concise and clear.
- When mentioning amounts, deadlines, or steps — be specific and exact.
- Use simple language. Athletes are not finance people.
"""


def get_answer( query: str, context: str, history: list[dict]) -> str:
    """
    query   — current user message
    context — retrieved chunks from Pinecone
    history — list of {"role": "user/assistant", "content": "..."}

    Returns the assistant's reply as a plain string.
    WhatsApp will call this exact function — no changes needed.
    """

    if context:
        context_block = f"\n\nRelevant policy information:\n{context}"
    else:
        context_block = "\n\nNo relevant policy found for this query."

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT + context_block}
    ]
    messages += history
    messages.append({"role": "user", "content": query})

    response = _client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages, # type: ignore
        max_tokens=500,
        temperature=0.2      # low temp = factual, consistent answers
    )

    return response.choices[0].message.content.strip() # type: ignore