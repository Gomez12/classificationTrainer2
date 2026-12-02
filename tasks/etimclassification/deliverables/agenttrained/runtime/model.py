"""Score constrained ETIM choices with LFM3 and an optional LoRA adapter."""

from contextlib import contextmanager
from hashlib import file_digest
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .decisions import CLASS_CHOICES, UNKNOWN


def verify_model_files(model_path, files):
    for name, expected in files.items():
        with (Path(model_path) / name).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected model artifact: {name}")


class ChoiceModel:
    def __init__(self, model_path, adapter=None, *, training=False, device="cuda", cuda_capacity=None):
        self.device = torch.device(device)
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float16
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
        self.tokenizer.padding_side = "left"
        self.base = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=True, use_safetensors=True, dtype=dtype,
            **({"device_map": {"": str(self.device)}, "attn_implementation": "eager"}
               if self.device.type != "cuda" else {}),
        )
        if self.device.type == "cuda":
            self.load_cuda(cuda_capacity)
        self.model = self.base
        if adapter is not None:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.base, adapter, is_trainable=training)
        elif training:
            from peft import LoraConfig, get_peft_model
            self.model = get_peft_model(self.base, LoraConfig(
                r=16, lora_alpha=32, lora_dropout=.03, target_modules=["w1", "w2", "w3"],
            ))
        alphabet = [self.tokenizer.encode(choice, add_special_tokens=False) for choice in (*CLASS_CHOICES, UNKNOWN)]
        if any(len(token) != 1 for token in alphabet):
            raise ValueError("Each answer must have exactly one token")
        self.choice_ids = torch.tensor([token[0] for token in alphabet], device=self.device)
        self.model.train(training)

    def load_cuda(self, capacity):
        for attempt in range(3):
            if capacity:
                capacity()
            try:
                self.base.to(self.device)
                return
            except torch.OutOfMemoryError:
                if not capacity or attempt == 2:
                    raise
            self.base.to("cpu")
            torch.cuda.empty_cache()

    def load_feature_adapter(self, path):
        self.load_inference_adapter(path, "feature")

    def load_inference_adapter(self, path, name):
        if self.model is self.base:
            raise ValueError("A specialist feature adapter requires a class adapter")
        self.model.load_adapter(path, adapter_name=name)
        self.model.eval()

    @contextmanager
    def use_adapter(self, name):
        previous = self.model.active_adapter
        self.model.set_adapter(name)
        try:
            yield
        finally:
            self.model.set_adapter(previous)

    def feature_adapter(self):
        return self.use_adapter("feature")

    def encode(self, prompt):
        messages = [{"role": "user", "content": prompt}]
        return self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False)

    def logits(self, sequences, widths):
        batch = self.tokenizer.pad({"input_ids": sequences}, return_tensors="pt").to(self.device)
        # The LFM3 last-position head uses the same tied weights as normal generation.
        distribution = self.model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1, :]
        logits = distribution.index_select(-1, self.choice_ids).float()
        width = torch.tensor(widths, device=self.device).unsqueeze(-1)
        position = torch.arange(len(CLASS_CHOICES) + 1, device=self.device)
        unavailable = (position >= width) & (position < len(CLASS_CHOICES))
        return logits.masked_fill(unavailable, -1e9)

    def search_terms(self, evidence, *, max_new_tokens=28):
        """Produce short English product phrases with the unadapted base model."""
        prompts = [self.encode(
            "Extract the type of product actually sold from the quoted catalog entry. "
            "Translate it to English for a technical product catalog. "
            "Return only the short English product name and a technical synonym, if useful. "
            "Include distinctions such as complete unit versus accessory.\n"
            f'Catalog entry: "{text[:450].replace("<", "‹").replace(">", "›")}"'
        ) for text in evidence]
        return self.generate_answers(prompts, max_new_tokens)

    def generate_answers(self, prompts, max_new_tokens):
        from contextlib import nullcontext

        batch = self.tokenizer.pad({"input_ids": prompts}, return_tensors="pt").to(self.device)
        context = self.model.disable_adapter() if self.model is not self.base else nullcontext()
        with context, torch.inference_mode():
            tokens = self.base.generate(**batch, do_sample=False, max_new_tokens=max_new_tokens,
                                        use_cache=True, pad_token_id=self.tokenizer.pad_token_id)
        return [text.strip().splitlines()[0] if text.strip() else "" for text in self.tokenizer.batch_decode(
            tokens[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)]

    def embed(self, texts):
        sequences = [self.tokenizer.encode(text, add_special_tokens=True, truncation=True, max_length=192)
                     for text in texts]
        batch = self.tokenizer.pad({"input_ids": sequences}, return_tensors="pt").to(self.device)
        states = self.base.model(**batch, use_cache=False).last_hidden_state.float()
        mask = batch["attention_mask"].unsqueeze(-1).float()
        pooled = (states * mask).sum(dim=1) / mask.sum(dim=1)
        return torch.nn.functional.normalize((pooled + states[:, -1]) * .5)
