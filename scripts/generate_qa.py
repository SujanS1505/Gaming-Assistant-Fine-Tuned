import pandas as pd
import json

class QAGenerator:
    def __init__(self, csv_path: str):
        self.df = pd.read_csv(csv_path)

    def generate_templates(self, row):
        game = row["title"]
        qa_pairs = [
            (f"What genre does {game} belong to?",
             f"{game} belongs to the {row['genre']} genre."),
            (f"On which platform is {game} available?",
             f"{game} is available on the {row['console']} platform."),
            (f"Who published {game}?",
             f"{game} was published by {row.get('publisher', 'Unknown')}.")
        ]
        return qa_pairs

    def build_instruction(self, question, answer):
        return {
            "instruction": "Answer the gaming-related question accurately.",
            "input": question,
            "output": answer
        }

    def run(self, output_path: str):
        samples = []
        self.df = self.df.dropna(subset=["title", "genre", "console"])

        for _, row in self.df.iterrows():
            for q, a in self.generate_templates(row):
                samples.append(self.build_instruction(q, a))

        with open(output_path, "w", encoding="utf-8") as f:
            for s in samples:
                f.write(json.dumps(s) + "\n")

        print(f"Generated {len(samples)} Q&A samples")


if __name__ == "__main__":
    generator = QAGenerator(r"E:\new projects\Finetuning -Gaming Q&A\data\raw\Video Games Data.csv")
    generator.run("data/processed/gaming_qa_tinyllama.jsonl")
