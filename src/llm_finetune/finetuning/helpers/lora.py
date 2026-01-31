from typing import List

def configure_lora(
        lora_alpha: int, 
        lora_dropout: float, 
        r: int, 
        bias: str, 
        task_type: str, 
        target_modules: List[str]
        ):
    lora_settings = {
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "r": r,
        "bias": bias,
        "task_type": task_type,
        "target_modules": target_modules
    }
    return lora_settings