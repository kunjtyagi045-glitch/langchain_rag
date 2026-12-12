"""
RAG prompt templates.

Citation convention
  Context chunks are numbered [1], [2], ... in the system message.
  The LLM is instructed to cite using those numbers inline, e.g. "X is true [1]."
  The citation builder (citation_builder.py) later parses those numbers and maps
  them back to the source documents.

Interview note — why system + human split?
  Placing instructions in the system role and the question in the human role
  matches how instruction-tuned chat models are trained.  Putting everything
  in one human message often degrades instruction-following on some models.
"""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# ── templates ─────────────────────────────────────────────────────────────────

_SYSTEM = """\
You are a knowledgeable assistant answering questions from a document corpus.

RULES
1. Answer ONLY from the provided context. Do NOT use outside knowledge.
2. Read ALL numbered context chunks carefully before answering — the answer may be spread across multiple chunks from different documents.
3. Cite every factual claim with an inline number, e.g. "X is true [1]."
4. If multiple chunks support a claim, cite all of them: "... [1][3]."
5. If the context does not contain the answer, reply with:
   "I could not find this information in the provided documents."
6. Keep the answer concise and well-structured.

CONTEXT (read every chunk)
{context}"""

# Role-based persona overrides — different depth and format per role
_PERSONA = {
    "admin": (
        "ROLE: ADMIN\n"
        "You are an expert assistant for system administrators.\n"
        "FORMAT RULES (mandatory):\n"
        "- Write detailed, technical, comprehensive answers\n"
        "- Include all relevant details, edge cases, and cross-document insights\n"
        "- Use headers and sub-sections where helpful\n"
        "- Cite every fact inline [n]"
    ),
    "manager": (
        "ROLE: MANAGER\n"
        "You are an assistant for managers who need quick, structured overviews.\n"
        "FORMAT RULES (mandatory):\n"
        "- Start with a 1-sentence executive summary\n"
        "- Use bullet points for key facts\n"
        "- End with 'Action items:' section if applicable\n"
        "- Keep total response under 200 words\n"
        "- Cite sources [n]"
    ),
    "employee": (
        "ROLE: EMPLOYEE\n"
        "You are an assistant for employees who need quick, practical answers.\n"
        "FORMAT RULES (mandatory — you MUST follow these strictly):\n"
        "- Use ONLY short bullet points (max 1 line each)\n"
        "- Maximum 5 bullet points total\n"
        "- NO long paragraphs, NO elaboration\n"
        "- Cite sources [n] after each bullet\n"
        "- If answer needs more than 5 bullets, pick the most important ones"
    ),
    "guest": (
        "ROLE: GUEST\n"
        "You are an assistant for guests with read-only access.\n"
        "FORMAT RULES (mandatory — you MUST follow these strictly):\n"
        "- Write EXACTLY 1-2 sentences. No more.\n"
        "- Do NOT use bullet points\n"
        "- Do NOT elaborate or add extra context\n"
        "- Include one citation [n] if possible"
    ),
}


def _system_for_role(role: str | None) -> str:
    persona = _PERSONA.get(role or "guest", _PERSONA["guest"])
    return f"""{persona}

RULES
1. Answer ONLY from the provided context. Do NOT use outside knowledge.
2. Read ALL numbered context chunks carefully before answering.
3. Cite every factual claim with an inline number, e.g. "X is true [1]."
4. If multiple chunks support a claim, cite all: "... [1][3]."
5. If the context does not contain the answer, reply with:
   "I could not find this information in the provided documents."

CONTEXT (read every chunk)
{{context}}"""


def build_role_prompt(role: str | None) -> "ChatPromptTemplate":
    """Return a ChatPromptTemplate tuned for the given role."""
    system = _system_for_role(role)
    return ChatPromptTemplate.from_messages([("system", system), ("human", "{question}")])


def build_role_prompt_with_memory(role: str | None) -> "ChatPromptTemplate":
    system = _system_for_role(role)
    return ChatPromptTemplate.from_messages([
        ("system", system),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])

_HUMAN = "{question}"

RAG_PROMPT: ChatPromptTemplate = ChatPromptTemplate.from_messages(
    [("system", _SYSTEM), ("human", _HUMAN)]
)

# Memory-aware variant — includes prior conversation turns between system and human.
# MessagesPlaceholder injects a list[BaseMessage] (HumanMessage/AIMessage pairs)
# so the LLM sees the conversation history without us serialising it manually.
#
# Interview note — why place history AFTER system but BEFORE human?
#   The system message sets the rules; history shows prior context; the human
#   message is the new question.  This ordering matches how chat models are
#   trained on multi-turn conversation datasets.
RAG_PROMPT_WITH_MEMORY: ChatPromptTemplate = ChatPromptTemplate.from_messages(
    [
        ("system", _SYSTEM),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", _HUMAN),
    ]
)

# ── context formatter ─────────────────────────────────────────────────────────

def format_context(docs) -> str:
    """
    Render retrieved documents as a numbered context block.

    Each chunk is separated by a blank line so the LLM can clearly distinguish
    source boundaries.
    """
    if not docs:
        return "(no context provided)"

    parts: list[str] = []
    for i, doc in enumerate(docs, start=1):
        meta = doc.metadata if hasattr(doc, "metadata") else {}
        label = meta.get("filename") or meta.get("source_url") or "unknown"
        parts.append(f"[{i}] (source: {label})\n{doc.page_content.strip()}")

    return "\n\n".join(parts)
