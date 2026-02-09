from datasets import load_dataset
from transformers import AutoTokenizer

class TokenizationPipeline:
    def __init__(self, model_name: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token

    def format_prompt(self, sample):
        return f"""### Instruction:
{sample['instruction']}

### Question:
{sample['input']}

### Answer:
{sample['output']}"""

    def tokenize(self, sample):
        text = self.format_prompt(sample)
        tokenized = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=512,
            return_tensors=None  # Return as lists, not tensors
        )
        # Add labels for causal language modeling (labels = input_ids)
        tokenized["labels"] = tokenized["input_ids"][:]
        return tokenized

    def run(self, data_path: str):
        dataset = load_dataset("json", data_files=data_path)
        return dataset.map(
            self.tokenize,
            remove_columns=dataset["train"].column_names
        )


if __name__ == "__main__":
    pipeline = TokenizationPipeline(
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    )
    tokenized = pipeline.run("data/processed/gaming_qa_tinyllama.jsonl")
