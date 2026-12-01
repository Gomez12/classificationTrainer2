"""Verify equivalent shared-transformer computation for numeric adapter comparisons."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
from statistics import median
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_evaluate import verify_checkpoint
from hill_model import assert_inputs, bounded_stop
from hill_numeric_model import INSTRUCTION, decision, logits, numeric_prompt, token_ids
from tasks.ezbaseclassification.deliverables.Cliscript.classify import load_reference
from teacher import FOLDER, PROGRESS, update_current

from runtime.semantic import SemanticModel


LAYER = re.compile(r"\.layers\.(\d+)\.")


def tree_prompt(catalog, evidence, language, paths):
    if not 0 < len(paths) <= 200 or len(set(paths)) != len(paths):
        raise ValueError("The numeric tree needs distinct catalog paths")
    locale = catalog.language(language if language != "und" else "nl-NL")
    tree = {}
    for number, path in enumerate(paths, start=1):
        first, second, third, leaf = catalog.labels(path, locale)
        tree.setdefault(first, {}).setdefault(second, {}).setdefault(third, []).append((number, leaf))
    catalog_lines = []
    for first, sections in tree.items():
        catalog_lines.append(f"# {first}")
        for second, families in sections.items():
            catalog_lines.append(f"## {second}")
            for third, options in families.items():
                catalog_lines.append(f"### {third}")
                catalog_lines.extend(f"{number} {leaf}" for number, leaf in options)
    content = "\n".join(["Article", json.dumps(evidence, ensure_ascii=False), "Catalog paths", *catalog_lines])
    content = content.replace("<", "\\u003c").replace(">", "\\u003e")
    return [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": content}]


class SharedAdapterSuffix:
    """Replay only layers at or after the first adapter weight, with the original forward's arguments."""

    def __init__(self, adapted):
        indexes = set()
        for config in adapted.peft_config.values():
            if config.peft_type != "LORA" or config.bias != "none" or config.modules_to_save:
                raise ValueError("Shared-prefix scoring requires only independent LoRA weights")
        for name, _ in adapted.named_parameters():
            if ".lora_" in name:
                match = LAYER.search(name)
                if match is None:
                    raise ValueError("An adapter changes a weight outside the decoder layers")
                indexes.add(int(match[1]))
        if not indexes:
            raise ValueError("The comparison has no verified decoder adapters")
        core = adapted.get_base_model()
        self.layers = list(core.model.layers[min(indexes):])
        self.norm = core.model.embedding_norm
        self.head = core.lm_head
        self.inputs = []

    @contextmanager
    def capture(self):
        self.inputs.clear()

        def remember(_, args, keywords):
            if len(args) != 1 or keywords.get("past_key_values") is not None:
                raise ValueError("Shared-prefix scoring requires an uncached ordinary forward")
            self.inputs.append((args[0] if not self.inputs else None, keywords))

        hooks = [layer.register_forward_pre_hook(remember, with_kwargs=True) for layer in self.layers]
        try:
            yield
        finally:
            for hook in hooks:
                hook.remove()

    def logits(self):
        if len(self.inputs) != len(self.layers):
            raise ValueError("The original forward did not traverse the expected decoder suffix")
        hidden = self.inputs[0][0]
        for layer, (_, kwargs) in zip(self.layers, self.inputs, strict=True):
            hidden = layer(hidden, **kwargs)
        normalized = self.norm(hidden)
        return self.head(normalized[:, -1:, :])[0, -1].float()


def load_models(progress, config):
    from peft import PeftModel

    os.environ.setdefault("HF_MODULES_CACHE", str(ROOT / ".artifacts/ezbaseclassification/web-test/transformers-modules"))
    reference = progress["model"]
    model = SemanticModel(ROOT / reference["download_path"], reference, device="mps")
    for position, (name, checkpoint) in enumerate(config["adapters"].items()):
        source = verify_checkpoint(checkpoint)
        if position == 0:
            model.model = PeftModel.from_pretrained(model.model, source, adapter_name=name, local_files_only=True)
        else:
            model.model.load_adapter(source, adapter_name=name, local_files_only=True)
    model.model.eval()
    return model


def selected_scores(model, values, ids, paths, elapsed):
    scores = values[ids[:len(paths) + 1]].tolist()
    result = decision(scores, paths, 0.75, elapsed)
    token = int(values.argmax())
    eligible = ids[:len(paths) + 1].tolist()
    result["free_option"] = eligible.index(token) if token in eligible else None
    return result


def validate_case(model, suffix, catalog, ids, case, adapters, policy):
    paths = case["menus"][policy]
    encoding = {}
    for name, template in (("previous", numeric_prompt), ("tree", tree_prompt)):
        encoding[name] = model.encode(template(catalog, case["evidence"], case["language"], paths))
    torch = model.torch
    reference, fitted = adapters
    with torch.inference_mode():
        model.model.set_adapter(reference)
        start = monotonic()
        with suffix.capture():
            initial = logits(model, encoding["tree"])
        torch.mps.synchronize()
        first = monotonic() - start
        model.model.set_adapter(fitted)
        start = monotonic()
        paired = suffix.logits()
        torch.mps.synchronize()
        reuse = monotonic() - start
        start = monotonic()
        expected = logits(model, encoding["tree"])
        torch.mps.synchronize()
        direct = monotonic() - start
        difference = float((paired - expected).abs().max())
        numeric_delta = float((paired[ids] - expected[ids]).abs().max())
        if difference != 0:
            raise ValueError(f"Shared transformer prefix changed exact model logits by {difference}")
    return {"id": case["id"], "group": case["group"], "expected": case["expected"], "cohort": case["cohort"],
            "language": case["language"], "format": case["format"], "paths": paths,
            "tokens": {name: data["input_ids"].shape[1] for name, data in encoding.items()},
            "seconds": {"reference_full": first, "fitted_full": direct, "fitted_suffix": reuse},
            "maximum_delta": difference, "numeric_delta": numeric_delta,
            "arms": {reference: selected_scores(model, initial, ids, paths, first),
                     fitted: selected_scores(model, expected, ids, paths, direct)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=90)
    catalog = load_reference()[2]
    model = load_models(progress, config)
    suffix = SharedAdapterSuffix(model.model)
    ids = token_ids(model)
    source = {case["id"]: case for descriptor in config["panels"] for case in rows(descriptor)}
    measured = []
    for key in config["selection"]:
        if monotonic() >= stop:
            break
        measured.append(validate_case(model, suffix, catalog, ids, source[key], tuple(config["adapters"]), config["policy"]))
        update_current(phase=f"Verified full and shared-prefix logits on {len(measured)} 200-route prompts", device="mps",
                       hill_metrics={"verified cases": len(measured)})
    if not measured:
        raise TimeoutError("There were no complete shared-prefix comparisons")
    trace = persist(FOLDER / f"{config['id']}.jsonl.gz", measured)
    seconds = monotonic() - started
    result = {"trace": trace, "count": len(measured), "seconds": seconds, "cases_per_minute": 60 * len(measured) / seconds,
              "summaries": {key: median(record["seconds"][key] for record in measured)
                            for key in ("reference_full", "fitted_full", "fitted_suffix")},
              "tokens": {name: median(row["tokens"][name] for row in measured) for name in ("previous", "tree")},
              "maximum_delta": max(row["maximum_delta"] for row in measured)}
    receipt = FOLDER / f"{config['id']}.json"
    write_json(receipt, result)
    update_current(phase=f"Verified identical shared-prefix logits on {len(measured)} complete cases", device="mps",
                   hill_metrics={"verified cases": len(measured), "pairs per minute": result["cases_per_minute"]},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)})


if __name__ == "__main__":
    main()
