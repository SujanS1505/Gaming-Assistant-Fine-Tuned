from transformers import TrainingArguments

class TrainingConfig:
    @staticmethod
    def get():
        return TrainingArguments(
            output_dir="./outputs/checkpoints",
            per_device_train_batch_size=1,
            gradient_accumulation_steps=16,
            learning_rate=2e-4,
            num_train_epochs=1,
            fp16=False,              # MUST be False on CPU
            bf16=False,
            logging_steps=10,
            save_steps=100,
            save_total_limit=1,
            report_to="none",
            use_cpu=True             # Force CPU training
        )
