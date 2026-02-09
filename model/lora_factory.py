from peft import LoraConfig, get_peft_model

class LoRAFactory:
    @staticmethod
    def apply(model):
        LoRA_config = LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM"
        )
        return get_peft_model(model, LoRA_config)
