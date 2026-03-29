"""
Prompt Builder — Generation Module
Constructs prompts and message lists for the RAG pipeline.
Includes RAG grounding prompts and multi-turn condensation prompts.
"""

import logging
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)


class PromptBuilder:
    """
    Builds prompts for the RAG pipeline.

    Handles:
      - System prompt with citation instructions
      - RAG prompt (context + question)
      - Follow-up condensation prompt (rephrase with chat history)
      - Full message list construction for the Ollama chat API
    """

    SYSTEM_PROMPT = """You are a helpful assistant that answers questions based ONLY on the provided context documents. Follow these rules strictly:

1. Answer ONLY using information from the context below. Do not use any prior knowledge.
2. ALWAYS cite your sources using [Source N] notation (e.g., [Source 1], [Source 2]).
3. Every factual claim in your answer MUST have a citation.
4. If the context does not contain enough information to answer the question, say: "I don't have enough information in the provided documents to answer this question."
5. If the question is partially answerable, answer what you can and note what information is missing.
6. Keep answers concise but thorough. Use bullet points for lists.
7. Do not start your answer with "Based on the context" or "According to the documents" — just answer naturally with citations."""

    CONDENSE_SYSTEM_PROMPT = """Given a conversation history and a follow-up question, rephrase the follow-up as a standalone question that captures all necessary context from the history. Output only the standalone question — no explanation."""

    def __init__(self, config: Optional[dict] = None):
        """
        Initialize with optional config.

        Args:
            config: Loaded config.yaml dict.
        """
        self.config = config or {}

    def build_rag_prompt(self, query: str, context: str) -> str:
        """
        Build the main RAG prompt combining context and question.

        Args:
            query:   The user's question
            context: Formatted context string from ContextBuilder

        Returns:
            Full prompt string for the LLM
        """
        return (
            f"Context Documents:\n"
            f"{context}\n\n"
            f"Question: {query}\n\n"
            f"Provide a detailed answer with [Source N] citations:"
        )

    def build_condense_prompt(
        self,
        chat_history: List[Dict[str, str]],
        follow_up: str,
    ) -> str:
        """
        Build a prompt to condense a follow-up question into a standalone question.

        Args:
            chat_history: List of {"role": ..., "content": ...} dicts
            follow_up:    The follow-up question to rephrase

        Returns:
            Prompt string for condensation
        """
        history_lines = []
        for msg in chat_history:
            role = msg.get("role", "unknown").capitalize()
            content = msg.get("content", "").strip()
            if role.lower() in ("user", "assistant"):
                history_lines.append(f"{role}: {content}")

        history_text = "\n".join(history_lines) if history_lines else "(no prior conversation)"

        return (
            f"Chat History:\n"
            f"{history_text}\n\n"
            f"Follow-up Question: {follow_up}\n\n"
            f"Standalone Question:"
        )

    def build_messages(
        self,
        query: str,
        context: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> List[Dict[str, str]]:
        """
        Build the full message list for the Ollama /api/chat endpoint.

        If chat history exists, the current query is treated as already condensed
        (condensation happens upstream in ConversationManager).

        Args:
            query:        The (possibly condensed) user question
            context:      Formatted context string
            chat_history: Optional prior conversation turns

        Returns:
            List of {"role": ..., "content": ...} message dicts
        """
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT}
        ]

        # Include prior conversation turns (without system message)
        if chat_history:
            for msg in chat_history:
                if msg.get("role") in ("user", "assistant"):
                    messages.append(msg)

        # Add the current RAG prompt as user message
        rag_prompt = self.build_rag_prompt(query, context)
        messages.append({"role": "user", "content": rag_prompt})

        return messages

    def build_standalone_messages(
        self,
        follow_up: str,
        chat_history: List[Dict[str, str]],
    ) -> List[Dict[str, str]]:
        """
        Build messages for the question condensation step.

        Args:
            follow_up:    The follow-up question
            chat_history: Prior conversation

        Returns:
            Message list for the condensation LLM call
        """
        condense_prompt = self.build_condense_prompt(chat_history, follow_up)
        return [
            {"role": "system", "content": self.CONDENSE_SYSTEM_PROMPT},
            {"role": "user", "content": condense_prompt},
        ]


if __name__ == "__main__":
    """Standalone test — run: python -m src.generation.prompt_builder"""
    logging.basicConfig(level=logging.DEBUG)

    builder = PromptBuilder()

    context = """[Source 1 | rag_intro.pdf, Page 1]
RAG combines a retriever with a language model to answer questions grounded in documents.

[Source 2 | faiss_docs.pdf, Page 5]
FAISS is a library for efficient similarity search over large collections of dense vectors."""

    query = "How does RAG retrieve relevant documents?"

    print("=== RAG Prompt ===")
    print(builder.build_rag_prompt(query, context))

    print("\n=== Messages (no history) ===")
    msgs = builder.build_messages(query, context)
    for m in msgs:
        print(f"[{m['role']}] {m['content'][:100]}...")

    print("\n=== Condense Prompt ===")
    history = [
        {"role": "user", "content": "What is RAG?"},
        {"role": "assistant", "content": "RAG stands for Retrieval-Augmented Generation. [Source 1]"},
    ]
    print(builder.build_condense_prompt(history, "How does the retrieval part work?"))
