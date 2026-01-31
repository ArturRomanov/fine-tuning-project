import os
import threading
from transformers import AutoTokenizer

class TokenizerProvider:
    _tokenizer: AutoTokenizer | None = None
    _lock = threading.Lock()
    _tokenizer_name: str | None = None
    _current_path_tokenizer: str = os.getcwd() + "/tokenizer"
    _tokenizer_max_length: int = None
    _tokenizer_truncation: bool = None

    @classmethod
    def configure_provider(
        cls, 
        tokenizer_name: str, 
        tokenizer_max_length: int, 
        tokenizer_truncation: bool, 
        current_path_tokenizer: str | None = None
        ):
        with cls._lock:
            cls._tokenizer_name = tokenizer_name
            cls._tokenizer_max_length = tokenizer_max_length
            cls._tokenizer_truncation = tokenizer_truncation
            if current_path_tokenizer:
                cls._current_path_tokenizer = current_path_tokenizer
    
    @classmethod
    def _create_tokenizer(cls) -> AutoTokenizer:
        return AutoTokenizer.from_pretrained(
            cls._tokenizer_name,
            cache_dir = cls._current_path_tokenizer,
            token = os.getenv("HUGGING_FACE_SECRET")
        )
    
    @classmethod
    def _configure_tokenizer(cls) -> None:
        if cls._tokenizer is not None:
            cls._tokenizer.pad_token = cls._tokenizer.unk_token
            cls._tokenizer.padding_side = "right"

    @classmethod
    def get_tokenizer(cls) -> AutoTokenizer:
        if cls._tokenizer is not None:
            return cls._tokenizer
        with cls._lock:
            if cls._tokenizer is None:
                cls._tokenizer = cls._create_tokenizer()
                cls._configure_tokenizer()
        return cls._tokenizer
    
    @classmethod
    def tokenize(cls, text: str):
        tokenizer = TokenizerProvider.get_tokenizer()
        return tokenizer(
            text,
            max_length = cls._tokenizer_max_length,
            truncation = cls._tokenizer_truncation
        )
    
    @classmethod
    def get_pad_token_id(cls) -> int:
        pad_token_id = TokenizerProvider.tokenize(TokenizerProvider.get_tokenizer().unk_token)["input_ids"][1]
        return pad_token_id
    
    @classmethod
    def reset(cls) -> None:
        with cls._lock:
            cls._tokenizer = None