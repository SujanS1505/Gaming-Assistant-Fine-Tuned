import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from transformers import Trainer
from model.model_factory import ModelFactory
from model.lora_factory import LoRAFactory
from configs.training_config import TrainingConfig
from scripts.tokenize_dataset import TokenizationPipeline

MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

def train():
    model, tokenizer = ModelFactory.create(MODEL_NAME)
    model = LoRAFactory.apply(model)

    tokenizer_pipeline = TokenizationPipeline(MODEL_NAME)
    dataset = tokenizer_pipeline.run(
        "data/processed/gaming_qa_tinyllama.jsonl"
    )
    dataset["train"] = dataset["train"].select(range(100))
    
    trainer = Trainer(
        model=model,
        args=TrainingConfig.get(),
        train_dataset=dataset["train"]
    )

    trainer.train()
    model.save_pretrained("./outputs/tinyllama-gaming-lora")

if __name__ == "__main__":
    train()
