"""Translate one UTF-8 JSON request using an explicit task-local bundle."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import re
import sys

from jsonschema import Draft202012Validator

from translation_prompt import PLACEHOLDER, copy_prompt, prompt


TASK = Path(__file__).resolve().parents[3]
SCHEMAS = Path(__file__).resolve().parents[1] / "schemas"
LIST_ITEM = re.compile(r"^[ \t]*[-*•][ \t]+(?=\S)")
INDENT = re.compile(r"^[ \t]*")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def local_path(relative):
    path = (TASK / relative).resolve()
    if not path.is_relative_to(TASK):
        raise ValueError("Bundle artifact must be inside the translation task")
    return path


def verify_files(directory, checksums):
    for name, expected in checksums.items():
        candidate = local_path(directory / name)
        with candidate.open("rb") as stream:
            actual = file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Changed bundle artifact: {name}")


def verified_files(artifact):
    directory = local_path(artifact["path"])
    verify_files(directory, artifact["files"])
    return directory


def validate(request, schema):
    failures = list(Draft202012Validator(read(SCHEMAS / f"{schema}.schema.json")).iter_errors(request))
    if failures:
        if schema == "request" and isinstance(request, dict):
            if request.get("sourcelanguage") == request.get("targetlanguage") and "targetlanguage" in request:
                raise ValueError("Source and target languages must differ")
        raise ValueError(f"Invalid {schema} JSON: {failures[0].message}")


def generate(model, tokenizer, request, minimum_tokens, prompt_builder):
    request_tokens = tokenizer(prompt_builder(tokenizer, request), add_special_tokens=False,
                               return_tensors="pt").to("cuda")
    source_tokens = len(tokenizer(request["text"], add_special_tokens=False).input_ids)
    prefix_length = request_tokens.input_ids.shape[-1]
    capacity = model.config.max_position_embeddings - prefix_length
    if capacity <= 0:
        raise ValueError("The request exceeds the model context limit")
    response_limit = min(capacity, max(minimum_tokens, 2 * source_tokens + 24))
    result = model.generate(**request_tokens, max_new_tokens=response_limit, do_sample=False, use_cache=True,
                            pad_token_id=tokenizer.eos_token_id)
    generated = result[0, prefix_length:]
    stop_ids = model.generation_config.eos_token_id or tokenizer.eos_token_id
    if isinstance(stop_ids, int):
        stop_ids = [stop_ids]
    if len(generated) >= response_limit and generated[-1].item() not in stop_ids:
        raise ValueError("The model exceeded the response limit")
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def translate_list(model, tokenizer, request, lines, minimum_tokens):
    result = []
    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line.strip():
            result.append(raw)
            continue
        prefix = (LIST_ITEM.match(line) or INDENT.match(line)).group()
        item = {**request, "text": line[len(prefix):]}
        output = generate(model, tokenizer, item, minimum_tokens, copy_prompt)
        if not output:
            raise ValueError("The model returned an empty list line")
        result.append(prefix + " ".join(output.splitlines()) + raw[len(line):])
    return "".join(result)


def translate(request, bundle):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("This translation bundle requires CUDA")
    model_path = verified_files(bundle["model"])
    adapter_path = verified_files(bundle["adapter"])
    native = AutoModelForCausalLM.from_pretrained(
        model_path, trust_remote_code=True, local_files_only=True, use_safetensors=True,
        dtype=torch.bfloat16, device_map={"": "cuda"},
    )
    model = PeftModel.from_pretrained(native, adapter_path, local_files_only=True).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    with torch.inference_mode():
        lines = request["text"].splitlines(keepends=True)
        if len(lines) > 1 and any(LIST_ITEM.match(line) for line in lines):
            translation = translate_list(model, tokenizer, request, lines, bundle["list_min_new_tokens"])
        else:
            translation = generate(model, tokenizer, request, bundle["evaluation_max_new_tokens"], prompt)
        if Counter(PLACEHOLDER.findall(translation)) != Counter(PLACEHOLDER.findall(request["text"])):
            raise ValueError("The translation changed the literal placeholders")
        return {"translation": translation}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--input", type=Path, help="Read the request from a file instead of stdin")
    args = parser.parse_args()
    try:
        request = read(args.input) if args.input else json.load(sys.stdin)
        validate(request, "request")
        bundle = read(args.bundle)
        verify_files(TASK, bundle["implementation"])
        result = translate(request, bundle)
        validate(result, "result")
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        print(f"Translation failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
