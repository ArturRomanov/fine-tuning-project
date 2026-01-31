import os
import threading
from langchain_ollama import OllamaLLM

class EvaluationLLMProvider:
    _llm_model: OllamaLLM | None = None
    _lock = threading.Lock()

    @classmethod
    def _default_model_name(cls) -> str:
        return os.getenv("OLLAMA_LLM_MODEL", "gpt-oss:120b")
    
    @classmethod
    def _create_llm_model(cls) -> OllamaLLM:
        return OllamaLLM(model=cls._default_model_name())

    @classmethod
    def get_llm_model(cls) -> OllamaLLM:
        if cls._llm_model is not None:
            return cls._llm_model
        with cls._lock:
            if cls._llm_model is None:
                cls._llm_model = cls._create_llm_model()
        return cls._llm_model
        
    @classmethod
    def reset(cls) -> None:
        with cls._lock:
            cls._llm_model = None