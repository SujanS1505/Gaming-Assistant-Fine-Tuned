from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch

BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
LORA_PATH = "./outputs/tinyllama-gaming-lora"

class GamingQAService:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            dtype=torch.float32
        )

        self.model = PeftModel.from_pretrained(base_model, LORA_PATH)
        self.model.eval()

    def ask(self, question: str):
        prompt = f"""
You are a gaming assistant.
Answer the question clearly and factually.

Question:
{question}

Answer:
"""

        inputs = self.tokenizer(prompt, return_tensors="pt")

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=80,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.1
            )

        # Only return generated answer part
        decoded = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return decoded.split("Answer:")[-1].strip()


def run_cli():
    service = GamingQAService()
    print("\n🎮 Gaming Q&A Assistant (type 'exit' to quit)\n")

    while True:
        question = input("👉 Ask a question: ").strip()
        if question.lower() in {"exit", "quit"}:
            print("👋 Bye! Happy gaming.")
            break

        answer = service.ask(question)
        print(f"\n🧠 Answer: {answer}\n")


if __name__ == "__main__":
    run_cli()
