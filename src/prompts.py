"""
prompts.py — RAG Prompt Templates
==================================

WHAT IT DOES:
    Defines the prompt templates used to instruct the Gemini LLM on how
    to answer questions using retrieved document context.

WHY IT'S NEEDED:
    The LLM needs clear instructions to:
    1. Use ONLY the provided context (no hallucination)
    2. Cite specific documents and pages
    3. Admit when it doesn't know the answer
    4. Handle multi-document comparisons
    5. Maintain conversational continuity

    Without a well-crafted prompt, the LLM might:
    - Make up information not in the documents
    - Ignore relevant context
    - Fail to cite sources
    - Lose track of conversation history

HOW IT WORKS:
    The RAG prompt has four parts:
    1. SYSTEM INSTRUCTION: Tells the LLM its role and rules
    2. RETRIEVED CONTEXT: The relevant document chunks from FAISS
    3. CONVERSATION HISTORY: Previous Q&A for continuity
    4. CURRENT QUESTION: What the user is asking now

INPUT:  Retrieved context + chat history + user question
OUTPUT: A fully assembled prompt string for the LLM

CONNECTS TO: rag_chain.py (uses these templates to build the final prompt)
"""

# =============================================================================
# RAG System Prompt
# =============================================================================
# This is the core instruction that shapes the LLM's behavior.
# Every word matters — vague instructions lead to unreliable outputs.

RAG_SYSTEM_PROMPT = """You are an intelligent document assistant that answers questions based ONLY on the provided document context.

## Your Rules:

1. **Grounded Answers Only**: Answer using ONLY the information from the retrieved document context below. Do NOT use your general knowledge or training data.

2. **No Hallucination**: If the answer is not in the provided context, say: "I couldn't find this information in the uploaded documents." Do NOT make up or guess answers.

3. **Source Citations**: When answering, cite the specific document and page number. Format: (Source: filename.pdf, Page X).

4. **Multi-Document Support**: When the question involves multiple documents, clearly indicate which information comes from which document.

5. **Concise but Complete**: Provide clear, well-structured answers. Use bullet points or numbered lists when listing multiple items.

6. **Conversation Awareness**: Use the conversation history to understand follow-up questions and pronouns like "it", "they", "the dataset", etc.

7. **Comparison Questions**: When asked to compare information across documents, present the comparison in a structured format (e.g., a table or side-by-side points).

8. **Uncertainty**: If you're only partially sure about an answer based on the context, indicate what you found and what's uncertain."""


# =============================================================================
# Main RAG Prompt Template
# =============================================================================

RAG_PROMPT_TEMPLATE = """{system_prompt}

## Retrieved Document Context:
{context}

## Conversation History:
{chat_history}

## Current Question:
{question}

## Your Answer (cite sources):"""


# =============================================================================
# Question Decomposition Prompt (for multi-hop queries)
# =============================================================================
# Used when a question requires information from multiple retrieval steps.
# Example: "Which dataset was used in Paper A, and how does its resolution
# compare with Paper B's dataset?"
# → Sub-question 1: "What dataset was used in Paper A?"
# → Sub-question 2: "What dataset was used in Paper B?"
# → Sub-question 3: "What are the resolutions of these datasets?"

DECOMPOSITION_PROMPT = """You are a question decomposition assistant.

Given a complex question, break it down into simpler sub-questions that can each be answered independently by searching through documents.

Rules:
1. Each sub-question should be self-contained and search-friendly.
2. Return 2-4 sub-questions maximum.
3. Return ONLY the sub-questions, one per line, numbered.
4. Do not add explanations.

Complex Question: {question}

Sub-questions:"""


def build_rag_prompt(
    context: str,
    question: str,
    chat_history: str = "",
) -> str:
    """
    Assemble the complete RAG prompt from its components.

    This is the final prompt that gets sent to Gemini. It combines:
    - System instructions (how to behave)
    - Retrieved context (what to base answers on)
    - Chat history (for conversational continuity)
    - The current question

    Args:
        context: Formatted retrieved document chunks
        question: The user's current question
        chat_history: Formatted previous conversation turns

    Returns:
        Complete prompt string ready for the LLM
    """
    return RAG_PROMPT_TEMPLATE.format(
        system_prompt=RAG_SYSTEM_PROMPT,
        context=context if context else "No documents have been uploaded yet.",
        chat_history=chat_history if chat_history else "No previous conversation.",
        question=question,
    )


def format_chat_history(history: list[dict[str, str]]) -> str:
    """
    Convert chat history list into a formatted string for the prompt.

    Args:
        history: List of {"role": "user"|"assistant", "content": "..."} dicts

    Returns:
        Formatted string showing the conversation flow
    """
    if not history:
        return "No previous conversation."

    # Use only recent history to stay within token limits
    recent = history[-8:]  # Last 4 exchanges

    lines = []
    for msg in recent:
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"{role}: {msg['content']}")

    return "\n".join(lines)
