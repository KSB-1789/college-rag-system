"""
LLM Handler Module
Manages interaction with Ollama for text generation
"""

import logging
from typing import List, Dict, Any, Optional
import json

import requests

from config import (
    MODEL_NAME,
    OLLAMA_BASE_URL,
    TEMPERATURE,
    MAX_TOKENS,
    TOP_P,
    TOP_K_LLM,
    SYSTEM_PROMPT,
    EXAM_MODE_PROMPT,
    ELI12_MODE_PROMPT,
    ENABLE_RESTAURANT_VERTICAL,
    RESTAURANT_SYSTEM_PROMPT,
    RAG_PROMPT_TEMPLATE,
    CITATION_FORMAT
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LLMHandler:
    """Handles communication with Ollama LLM"""
    
    def __init__(
        self,
        model_name: str = MODEL_NAME,
        base_url: str = OLLAMA_BASE_URL
    ):
        self.model_name = model_name
        self.base_url = base_url
        self.api_url = f"{base_url}/api/generate"
        self._verify_setup()
        logger.info(f"LLM Handler initialized with model: {model_name}")
    
    def _verify_setup(self):
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            response.raise_for_status()
            models = response.json().get("models", [])
            model_names = [model["name"] for model in models]
            
            if not any(self.model_name in name for name in model_names):
                logger.warning(f"Model {self.model_name} not found. Available models: {model_names}")
                logger.warning(f"Run: ollama pull {self.model_name}")
            else:
                logger.info(f"Model {self.model_name} is available")
        except requests.exceptions.RequestException as e:
            logger.error(f"Cannot connect to Ollama at {self.base_url}")
            logger.error("Make sure Ollama is running: ollama serve")
            raise ConnectionError(f"Ollama not available: {e}")
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = TEMPERATURE,
        max_tokens: int = MAX_TOKENS,
        stream: bool = False
    ) -> str:

        if system_prompt is None:
            system_prompt = SYSTEM_PROMPT
        
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "system": system_prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "top_p": TOP_P,
                "top_k": TOP_K_LLM
            }
        }
        
        try:
            logger.info(f"Generating response with model: {self.model_name}")
            response = requests.post(self.api_url, json=payload, timeout=120)
            response.raise_for_status()
            result = response.json()
            generated_text = result.get("response", "").strip()
            
            if not generated_text:
                logger.warning("Empty response from LLM")
                return "I apologize, but I couldn't generate a response. Please try again."
            
            logger.info(f"Generated response ({len(generated_text)} chars)")
            return generated_text
            
        except requests.exceptions.Timeout:
            logger.error("LLM request timed out")
            return "I apologize, but the request took too long. Please try again."
        except requests.exceptions.ConnectionError:
            logger.error("Cannot connect to Ollama")
            return "Error: Cannot connect to Ollama. Please run `ollama serve`."
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return f"Error: Unable to generate response. {str(e)}"
    
    def generate_with_retrieval(
        self,
        query: str,
        retrieved_docs: List[Dict[str, Any]],
        mode: str = "normal",
        conversation_history: Optional[List[Dict[str, str]]] = None
    ) -> Dict[str, Any]:

        # Select base system prompt (Phase 5: restaurant vertical)
        if mode == "restaurant" and ENABLE_RESTAURANT_VERTICAL:
            system_prompt = RESTAURANT_SYSTEM_PROMPT
        elif mode == "exam":
            system_prompt = EXAM_MODE_PROMPT
        elif mode == "eli12":
            system_prompt = ELI12_MODE_PROMPT
        else:
            system_prompt = SYSTEM_PROMPT
        
        # Bias toward structured content for syllabus/coverage questions (still context-only)
        meta_bias = """
When the question is about syllabus, tests, units, or coverage, prefer citing content from the context that lists lecture numbers, topics, or tables. Do not add information that is not in the context.
"""
        system_prompt = system_prompt + "\n" + meta_bias

        # Build context
        context_parts = []
        sources = []
        
        for i, doc in enumerate(retrieved_docs, 1):
            text = doc["text"]
            metadata = doc["metadata"]
            score = doc["score"]
            
            citation = CITATION_FORMAT.format(
                doc_name=metadata["source_file"],
                page=metadata["page_number"]
            )
            
            context_parts.append(f"[Source {i}] {citation}\n{text}")
            sources.append({
                "index": i,
                "file": metadata["source_file"],
                "page": metadata["page_number"],
                "text": text,
                "score": score
            })
        
        context = "\n\n".join(context_parts)
        
        # Add conversation history
        if conversation_history:
            history_text = "\n".join([
                f"{turn['role']}: {turn['content']}"
                for turn in conversation_history[-5:]
            ])
            full_prompt = f"Previous conversation:\n{history_text}\n\n{RAG_PROMPT_TEMPLATE}"
        else:
            full_prompt = RAG_PROMPT_TEMPLATE
        
        prompt = full_prompt.format(
            context=context,
            question=query
        )
        
        answer = self.generate(
            prompt=prompt,
            system_prompt=system_prompt
        )
        
        return {
            "answer": answer,
            "sources": sources,
            "query": query,
            "mode": mode,
            "num_sources": len(sources)
        }
    
    def suggest_followup_questions(
        self,
        query: str,
        answer: str,
        sources: List[Dict[str, Any]]
    ) -> List[str]:

        prompt = f"""Based on this Q&A, suggest 3 relevant follow-up questions a student might ask.
Only suggest questions that could be answered from the same source material.

Question: {query}
Answer: {answer}

Provide exactly 3 follow-up questions, one per line:"""
        
        suggestions = self.generate(
            prompt=prompt,
            temperature=0.7,
            max_tokens=200
        )
        
        questions = [q.strip() for q in suggestions.split("\n") if q.strip()]
        return questions[:3]


class ConversationManager:
    """Manages conversation state and memory"""
    
    def __init__(self, max_turns: int = 10):
        self.max_turns = max_turns
        self.history: List[Dict[str, str]] = []
    
    def add_turn(self, role: str, content: str):
        self.history.append({"role": role, "content": content})
        if len(self.history) > self.max_turns * 2:
            self.history = self.history[-(self.max_turns * 2):]
    
    def get_history(self) -> List[Dict[str, str]]:
        return self.history.copy()
    
    def clear(self):
        self.history.clear()
    
    def export_to_file(self, filepath: str):
        with open(filepath, "w") as f:
            json.dump(self.history, f, indent=2)
    
    def load_from_file(self, filepath: str):
        with open(filepath, "r") as f:
            self.history = json.load(f)


_llm_handler: Optional[LLMHandler] = None

def get_llm_handler() -> LLMHandler:
    global _llm_handler
    if _llm_handler is None:
        _llm_handler = LLMHandler()
    return _llm_handler
