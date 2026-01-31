import os
from typing import Dict, Any, Optional
import threading
from transformers import AutoModelForCausalLM
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model

class LLMProvider:
    _llm: AutoModelForCausalLM | None = None
    _lock = threading.Lock()
    _llm_name: str | None = None
    _current_path_llm: str = os.getcwd() + "/model"
    _pad_token_id: int = None
    _use_cache: bool = None
    _enable_gradient_checkpointing: bool = None
    _lora_settings: Dict[str, Any] = None

    @classmethod
    def configure_provider(
        cls, 
        llm_name: str, 
        pad_token_id: int, 
        use_cache: bool | None = None, 
        enable_gradient_checkpointing: bool | None = None, 
        current_path_llm: str | None = None,
        lora_settings: Optional[Dict[str, Any]] = None
        ):
        with cls._lock:
            cls._llm_name = llm_name
            cls._pad_token_id = pad_token_id
            if use_cache is not None:
                cls._use_cache = use_cache
            if enable_gradient_checkpointing is not None:
                cls._enable_gradient_checkpointing = enable_gradient_checkpointing
            if current_path_llm:
                cls._current_path_llm = current_path_llm
            if lora_settings is not None:
                cls._lora_settings = lora_settings
    
    @classmethod
    def _create_llm(cls) -> AutoModelForCausalLM:
        return AutoModelForCausalLM.from_pretrained(
            cls._llm_name,
            cache_dir = cls._current_path_llm,
            token = os.getenv("HUGGING_FACE_SECRET")
        )
    
    @classmethod
    def _configure_llm(cls, llm) -> AutoModelForCausalLM:
        if llm is not None:
            llm.pad_token_id = cls._pad_token_id
            if cls._use_cache:
                llm.use_cache = cls._use_cache
            if cls._enable_gradient_checkpointing:
                llm.gradient_checkpointing_enable()
        return llm

    @classmethod
    def get_llm(cls) -> AutoModelForCausalLM:
        if cls._llm is not None:
            return cls._llm
        with cls._lock:
            if cls._llm is None:
                base = cls._create_llm()
                base_configured = cls._configure_llm(base)
                cls._llm = cls._apply_lora(base_configured)
        return cls._llm

    @classmethod
    def _apply_lora(cls, llm) -> AutoModelForCausalLM:
        if not cls._lora_settings:
            return llm
        llm = prepare_model_for_kbit_training(llm)
        peft_cfg = LoraConfig(
            lora_alpha=cls._lora_settings["lora_alpha"], 
            lora_dropout=cls._lora_settings["lora_dropout"], 
            r=cls._lora_settings["r"], 
            bias=cls._lora_settings["bias"],
            task_type=cls._lora_settings["task_type"], 
            target_modules=cls._lora_settings["target_modules"]
        )
        return get_peft_model(llm, peft_cfg)

    @classmethod
    def reset(cls) -> None:
        with cls._lock:
            cls._llm = None
            cls._lora_settings = None