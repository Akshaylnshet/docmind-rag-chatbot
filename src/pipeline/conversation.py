"""
Conversation Manager — Pipeline Module
Manages multi-turn chat history, question condensation, and persistence.
"""

import json
import logging
import time
from pathlib import Path
from typing import List, Dict, Optional, Any

logger = logging.getLogger(__name__)


class ConversationManager:
    """
    Manages conversation history for multi-turn RAG chat.

    Responsibilities:
      - Store user/assistant turns with timestamps
      - Trim history to max_history turns
      - Condense follow-up questions into standalone questions
      - Export conversation to Markdown
      - Save/load conversations from JSON
    """

    def __init__(self, max_history: int = 10):
        """
        Initialize a new conversation.

        Args:
            max_history: Maximum number of turns (user+assistant pairs) to keep
        """
        self.max_history = max_history
        self._history: List[Dict[str, Any]] = []  # Full history with timestamps
        self._start_time = time.time()
        logger.debug(f"ConversationManager initialized (max_history={max_history})")

    # ── History Management ────────────────────────────────────────────────────

    def add_turn(self, role: str, content: str, metadata: Optional[Dict] = None):
        """
        Add a message turn to the conversation history.

        Args:
            role:     "user" or "assistant"
            content:  The message text
            metadata: Optional dict (e.g., latency, sources, citations)
        """
        if role not in ("user", "assistant"):
            logger.warning(f"Unknown role '{role}' — expected 'user' or 'assistant'")

        turn = {
            "role": role,
            "content": content,
            "timestamp": time.time(),
            "metadata": metadata or {},
        }
        self._history.append(turn)

        # Trim: keep only the last max_history pairs (2 × max_history messages)
        max_messages = self.max_history * 2
        if len(self._history) > max_messages:
            removed = len(self._history) - max_messages
            self._history = self._history[removed:]
            logger.debug(f"History trimmed: removed {removed} oldest message(s)")

    def get_history(self) -> List[Dict[str, str]]:
        """
        Return conversation history in Ollama message format.

        Returns:
            List of {"role": ..., "content": ...} dicts (no timestamps/metadata)
        """
        return [
            {"role": h["role"], "content": h["content"]}
            for h in self._history
        ]

    def get_full_history(self) -> List[Dict[str, Any]]:
        """Return full history including timestamps and metadata."""
        return list(self._history)

    def has_history(self) -> bool:
        """Return True if there is at least one prior turn."""
        return len(self._history) > 0

    def turn_count(self) -> int:
        """Return number of individual messages (not pairs)."""
        return len(self._history)

    def clear(self):
        """Reset the conversation to empty."""
        self._history = []
        self._start_time = time.time()
        logger.debug("Conversation cleared.")

    # ── Question Condensation ─────────────────────────────────────────────────

    def get_condensed_question(
        self,
        follow_up: str,
        llm_engine,
        prompt_builder=None,
    ) -> str:
        """
        Rephrase a follow-up question as a standalone question using the LLM.
        If there's no history, returns the follow-up as-is.

        Args:
            follow_up:      The follow-up question from the user
            llm_engine:     OllamaEngine instance for condensation
            prompt_builder: PromptBuilder instance (optional, creates one if None)

        Returns:
            Standalone question string
        """
        if not self.has_history():
            return follow_up

        if prompt_builder is None:
            from src.generation.prompt_builder import PromptBuilder
            prompt_builder = PromptBuilder()

        history = self.get_history()
        messages = prompt_builder.build_standalone_messages(follow_up, history)

        try:
            condensed = llm_engine.chat(messages, temperature=0.1, max_tokens=256)
            condensed = condensed.strip()
            if condensed and condensed != follow_up:
                logger.debug(f"Condensed: '{follow_up}' → '{condensed}'")
            return condensed or follow_up
        except Exception as e:
            logger.warning(f"Question condensation failed: {e}. Using original question.")
            return follow_up

    # ── Export ────────────────────────────────────────────────────────────────

    def export_markdown(self) -> str:
        """
        Export the full conversation as readable Markdown.

        Returns:
            Markdown string of the conversation
        """
        lines = ["# RAG Chatbot Conversation", ""]
        duration = time.time() - self._start_time
        lines.append(f"*Session duration: {duration:.0f}s | {len(self._history)} messages*\n")

        for i, turn in enumerate(self._history, 1):
            role = turn["role"].capitalize()
            content = turn["content"]
            ts = turn.get("timestamp", 0)

            lines.append(f"### {i}. {role}")
            lines.append(content)

            # Add citation info if available
            meta = turn.get("metadata", {})
            if meta.get("citations"):
                lines.append(f"\n{meta['citations']}")

            lines.append("")

        return "\n".join(lines)

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str):
        """
        Save the conversation to a JSON file.

        Args:
            path: File path to save to (will create parent dirs)
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "start_time": self._start_time,
            "max_history": self.max_history,
            "history": self._history,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.info(f"Conversation saved: {path}")

    def load(self, path: str):
        """
        Load a conversation from a JSON file.

        Args:
            path: File path to load from
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Conversation file not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self._start_time = data.get("start_time", time.time())
        self.max_history = data.get("max_history", self.max_history)
        self._history = data.get("history", [])
        logger.info(f"Conversation loaded: {len(self._history)} messages from {path}")


if __name__ == "__main__":
    """Standalone test — run: python -m src.pipeline.conversation"""
    logging.basicConfig(level=logging.DEBUG)

    mgr = ConversationManager(max_history=5)
    mgr.add_turn("user", "What is RAG?")
    mgr.add_turn("assistant", "RAG stands for Retrieval-Augmented Generation. [Source 1]",
                 metadata={"citations": "[1] rag_paper.pdf, Page 3"})
    mgr.add_turn("user", "How does the retrieval part work?")
    mgr.add_turn("assistant", "The retriever uses FAISS for semantic search. [Source 2]")

    print("=== History ===")
    for m in mgr.get_history():
        print(f"  [{m['role']}] {m['content'][:60]}")

    print(f"\nTurn count: {mgr.turn_count()}")
    print(f"Has history: {mgr.has_history()}")

    print("\n=== Markdown Export ===")
    print(mgr.export_markdown()[:500])

    print("\n=== Save & Load ===")
    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        tmp_path = f.name
    mgr.save(tmp_path)
    mgr2 = ConversationManager()
    mgr2.load(tmp_path)
    print(f"Loaded {mgr2.turn_count()} messages")
    os.unlink(tmp_path)
