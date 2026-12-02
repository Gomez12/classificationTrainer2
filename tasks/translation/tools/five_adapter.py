"""Initialize the trainable adapter for the current CUDA experiment."""

from peft import LoraConfig, PeftModel, get_peft_model


def trainable(base, parent, rank):
    if parent is not None:
        return PeftModel.from_pretrained(base, parent, is_trainable=True)
    return get_peft_model(
        base,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=rank,
            lora_alpha=2 * rank,
            target_modules="all-linear",
        ),
    )
