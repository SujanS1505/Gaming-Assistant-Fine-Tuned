import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

class ModelFactory:
    @staticmethod
    def create(model_name: str):
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="cpu",         # Force CPU device
            dtype=torch.float32       # Use float32 for CPU
        )
        return model, tokenizer
