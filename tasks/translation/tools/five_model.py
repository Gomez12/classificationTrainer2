"""Load a verified, allowlisted model on CUDA."""

from transformers import AutoModelForCausalLM, AutoTokenizer

from experiment import ROOT, digest, read_json, torch, verify_models


def load(config):
    reference = read_json(config)
    verify_models([reference])
    folder = ROOT / reference["download_path"]
    for name, expected in reference["files"].items():
        if digest(folder / name) != expected:
            raise ValueError(f"Changed model artifact: {name}")
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        folder, trust_remote_code=True, local_files_only=True, use_safetensors=True,
        dtype=torch.bfloat16, device_map={"": "cuda"},
    ).eval()
    return reference, tokenizer, model
