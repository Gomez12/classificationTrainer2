"""Offline, constrained semantic choice using the verified LFM3 checkpoint."""

import hashlib
import json
import os
from pathlib import Path
from string import ascii_uppercase
from time import perf_counter


CHOICES = ascii_uppercase[:12]
ABSTAIN = "X"


def verify_local(directory, reference):
    for name, checksum in reference["files"].items():
        artifact = directory / name
        if not artifact.is_file():
            raise FileNotFoundError(f"Required model file is missing: {artifact}")
        with artifact.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
                raise ValueError(f"Model checksum mismatch: {name}")


def messages(instructions, product, catalog, paths):
    records = []
    for option, leaf in zip(CHOICES, paths):
        records.append({
            "option": option,
            "dutch": catalog.labels(leaf, "nl-NL")[1:],
            "english": catalog.labels(leaf, "en")[2:],
        })
    body = json.dumps({"product": product, "options": records}, ensure_ascii=False)
    body = body.replace("<", "\\u003c").replace(">", "\\u003e")
    return [{"role": "system", "content": instructions}, {"role": "user", "content": body}]


class SemanticModel:
    def __init__(self, model_dir, reference, device="auto", adapter=None):
        verify_local(model_dir, reference)
        os.environ.setdefault("HF_HOME", str(Path.home() / ".cache" / "teacher-agenttrained"))
        os.environ["HF_HUB_OFFLINE"] = "1"
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device
        if device == "cpu":
            torch.set_num_threads(min(4, os.cpu_count() or 1))
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir, trust_remote_code=True, local_files_only=True, use_safetensors=True,
            dtype=torch.float32 if device == "cpu" else torch.float16, device_map={"": device},
        )
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter, local_files_only=True)
        self.model.eval()
        self.tokens = {}
        for letter in CHOICES + ABSTAIN:
            for form in (letter, " " + letter, "\n" + letter):
                ids = self.tokenizer.encode(form, add_special_tokens=False)
                if len(ids) == 1:
                    self.tokens.setdefault(letter, []).append(ids[0])
            if not self.tokens.get(letter):
                raise RuntimeError(f"No single-token encoding for option {letter}")

    def encode(self, conversation):
        return self.tokenizer.apply_chat_template(
            conversation, tokenize=True, add_generation_prompt=True, enable_thinking=False,
            return_dict=True, return_tensors="pt",
        ).to(self.device)

    def choose(self, conversation, count):
        data = self.encode(conversation)
        letters = CHOICES[:count] + ABSTAIN
        started = perf_counter()
        with self.torch.inference_mode():
            logits = self.model(**data, use_cache=False, logits_to_keep=1).logits[0, -1]
            groups = self.torch.stack([logits[self.tokens[letter]].max() for letter in letters]).tolist()
        return dict(zip(letters, groups)), perf_counter() - started


def comparison_messages(instructions, product, catalog, paths, language):
    tag = catalog.language(language if language != "und" else "nl")
    rows = []
    for letter, path in zip(CHOICES, paths):
        labels = catalog.labels(path, tag)
        english = catalog.labels(path, "en")[-1]
        label = " > ".join(value or "" for value in labels[1:])
        if tag != "en" and english:
            label += f" | {english}"
        rows.append(f"{letter}. {json.dumps(label, ensure_ascii=False)}")
    rows.append("X. Insufficient evidence or no matching option")
    quoted = json.dumps(product, ensure_ascii=False)
    body = ("Article: " + quoted + "\n" + "\n".join(rows) + "\nAnswer with one letter.")
    body = body.replace("<", "\\u003c").replace(">", "\\u003e")
    return [{"role": "system", "content": instructions}, {"role": "user", "content": body}]
