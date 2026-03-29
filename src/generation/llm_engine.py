"""
Ollama LLM Engine — Generation Module
Interface to the local Ollama API for text generation and chat.
Supports blocking and streaming modes with robust error handling.
"""

import json
import time
import logging
from typing import List, Dict, Any, Optional, Generator

import requests

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "mistral"


class OllamaEngine:
    """
    Interface to a locally running Ollama server.

    Supports:
      - Blocking generation (/api/generate)
      - Streaming generation (yield tokens as they arrive)
      - Multi-turn chat (/api/chat)
      - Health checks and model verification
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        config: Optional[dict] = None,
    ):
        """
        Initialize and verify the Ollama connection.

        Args:
            model_name: Ollama model to use (e.g., "mistral", "llama3")
            base_url:   Ollama server URL (default: http://localhost:11434)
            config:     Loaded config.yaml dict
        """
        ollama_cfg = (config or {}).get("ollama", {})
        self.model_name: str = model_name or ollama_cfg.get("model", DEFAULT_MODEL)
        self.base_url: str = (base_url or ollama_cfg.get("base_url", DEFAULT_BASE_URL)).rstrip("/")
        self.temperature: float = ollama_cfg.get("temperature", 0.3)
        self.max_tokens: int = ollama_cfg.get("max_tokens", 1024)
        self.timeout: int = ollama_cfg.get("timeout", 60)

        self._verify_connection()

    # ── Connection Verification ───────────────────────────────────────────────

    def _verify_connection(self):
        """Check Ollama is running and the model is available."""
        if not self.health_check():
            logger.error(
                "\n❌ Ollama is not running!\n"
                "   → On macOS: open the Ollama app from Applications\n"
                "   → Or run in terminal: ollama serve\n"
                "   → Then re-run this script."
            )
            raise ConnectionError("Ollama server is not reachable at " + self.base_url)

        available_models = self._list_models()
        model_names = [m.get("name", "").split(":")[0] for m in available_models]

        if self.model_name not in model_names and not any(
            self.model_name in m for m in model_names
        ):
            logger.warning(
                f"\n⚠️  Model '{self.model_name}' not found in Ollama.\n"
                f"   Available models: {model_names}\n"
                f"   Pull the model with: ollama pull {self.model_name}"
            )

        logger.info(f"Ollama connected: model={self.model_name}, url={self.base_url}")

    def health_check(self) -> bool:
        """Return True if the Ollama server is reachable."""
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return r.status_code == 200
        except requests.exceptions.RequestException:
            return False

    def _list_models(self) -> List[Dict]:
        """Return list of available Ollama models."""
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=10)
            r.raise_for_status()
            return r.json().get("models", [])
        except Exception as e:
            logger.warning(f"Could not list Ollama models: {e}")
            return []

    def get_available_models(self) -> List[str]:
        """Return names of all pulled Ollama models."""
        return [m.get("name", "") for m in self._list_models()]

    def get_model_info(self) -> Dict[str, Any]:
        """Return information about the current model."""
        try:
            r = requests.post(
                f"{self.base_url}/api/show",
                json={"name": self.model_name},
                timeout=10,
            )
            r.raise_for_status()
            data = r.json()
            return {
                "model": self.model_name,
                "parameters": data.get("parameters", "unknown"),
                "quantization": data.get("details", {}).get("quantization_level", "unknown"),
                "family": data.get("details", {}).get("family", "unknown"),
            }
        except Exception as e:
            return {"model": self.model_name, "error": str(e)}

    # ── Blocking Generation ───────────────────────────────────────────────────

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        Generate a completion for the given prompt (blocking).

        Args:
            prompt:        User prompt text
            system_prompt: System instructions for the model
            temperature:   Sampling temperature (0=deterministic, 1=creative)
            max_tokens:    Max tokens to generate

        Returns:
            Generated text string
        """
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature or self.temperature,
                "num_predict": max_tokens or self.max_tokens,
            },
        }
        if system_prompt:
            payload["system"] = system_prompt

        t0 = time.time()
        try:
            r = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=self.timeout,
            )
            r.raise_for_status()
            data = r.json()
            response_text = data.get("response", "")
            elapsed = time.time() - t0
            logger.info(
                f"Generated: prompt={len(prompt)} chars, "
                f"response={len(response_text)} chars, time={elapsed:.1f}s"
            )
            return response_text
        except requests.exceptions.Timeout:
            logger.error(f"Ollama request timed out after {self.timeout}s")
            raise TimeoutError(f"LLM generation timed out after {self.timeout}s")
        except requests.exceptions.ConnectionError:
            logger.error("Cannot connect to Ollama. Is it running?")
            raise ConnectionError("Ollama server unreachable. Run: ollama serve")
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            raise

    def generate_stream(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Generator[str, None, None]:
        """
        Generate a streaming completion, yielding tokens as they arrive.
        Parses NDJSON response from Ollama.

        Args:
            prompt:        User prompt
            system_prompt: System instructions
            temperature:   Sampling temperature
            max_tokens:    Max tokens to generate

        Yields:
            String tokens as they are generated
        """
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": True,
            "options": {
                "temperature": temperature or self.temperature,
                "num_predict": max_tokens or self.max_tokens,
            },
        }
        if system_prompt:
            payload["system"] = system_prompt

        try:
            with requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                stream=True,
                timeout=self.timeout,
            ) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line:
                        continue
                    try:
                        data = json.loads(line.decode("utf-8"))
                        token = data.get("response", "")
                        if token:
                            yield token
                        if data.get("done", False):
                            break
                    except json.JSONDecodeError:
                        continue
        except requests.exceptions.ConnectionError:
            raise ConnectionError("Ollama server unreachable during streaming.")
        except Exception as e:
            logger.error(f"Streaming generation failed: {e}")
            raise

    # ── Multi-turn Chat ───────────────────────────────────────────────────────

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        Send a multi-turn conversation to the /api/chat endpoint.

        Args:
            messages: List of {"role": "user"/"assistant"/"system", "content": "..."}
            temperature: Sampling temperature
            max_tokens: Max tokens to generate

        Returns:
            Assistant response string
        """
        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature or self.temperature,
                "num_predict": max_tokens or self.max_tokens,
            },
        }

        t0 = time.time()
        try:
            r = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout,
            )
            r.raise_for_status()
            data = r.json()
            response = data.get("message", {}).get("content", "")
            logger.info(
                f"Chat: {len(messages)} messages → {len(response)} chars in {time.time()-t0:.1f}s"
            )
            return response
        except Exception as e:
            logger.error(f"Chat request failed: {e}")
            raise

    def chat_stream(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Generator[str, None, None]:
        """
        Streaming version of chat — yields tokens as they arrive.

        Args:
            messages: List of conversation messages
            temperature: Sampling temperature
            max_tokens: Max tokens to generate

        Yields:
            String tokens
        """
        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": temperature or self.temperature,
                "num_predict": max_tokens or self.max_tokens,
            },
        }

        try:
            with requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                stream=True,
                timeout=self.timeout,
            ) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line:
                        continue
                    try:
                        data = json.loads(line.decode("utf-8"))
                        token = data.get("message", {}).get("content", "")
                        if token:
                            yield token
                        if data.get("done", False):
                            break
                    except json.JSONDecodeError:
                        continue
        except Exception as e:
            logger.error(f"Chat stream failed: {e}")
            raise


if __name__ == "__main__":
    """Standalone test — run: python -m src.generation.llm_engine"""
    logging.basicConfig(level=logging.INFO)

    engine = OllamaEngine()

    print("=== Health Check ===")
    print(f"Ollama running: {engine.health_check()}")
    print(f"Available models: {engine.get_available_models()}")

    print("\n=== Blocking Generation ===")
    response = engine.generate("What is 2 + 2? Answer in one sentence.")
    print(f"Response: {response}")

    print("\n=== Streaming Generation ===")
    print("Response: ", end="", flush=True)
    for token in engine.generate_stream("Name three programming languages. Be brief."):
        print(token, end="", flush=True)
    print()
