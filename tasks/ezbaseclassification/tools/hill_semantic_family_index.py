"""Archive reproducible family vectors from the allowlisted LFM3 checkpoint."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

import numpy as np

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import verify_checkpoint
from hill_model import assert_inputs, bounded_stop, load_components
from teacher import CATALOG, FOLDER, PROGRESS, update_current


def representations(model, texts, *, middle_layer, max_tokens):
    """Pool content positions from a middle block and the final normalized block."""
    torch = model.torch
    tokenizer = model.tokenizer
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    encoded = tokenizer(texts, padding=True, truncation=True, max_length=max_tokens,
                        return_tensors="pt").to(model.device)
    identity = encoded["attention_mask"]
    if (identity.sum(dim=1) == 0).any():
        raise ValueError("A product representation has no content tokens")
    base = model.model.get_base_model() if hasattr(model.model, "get_base_model") else model.model
    network = base.model
    middle = []

    def pool(hidden):
        weights = identity.unsqueeze(-1).float()
        mean = (hidden.float() * weights).sum(dim=1) / weights.sum(dim=1)
        return torch.nn.functional.normalize(mean, dim=-1).cpu().numpy()

    def capture(_module, _args, result):
        middle.append(pool(result))

    handle = network.layers[middle_layer - 1].register_forward_hook(capture)
    try:
        with torch.inference_mode():
            final = pool(network(**encoded, use_cache=False).last_hidden_state)
    finally:
        handle.remove()
    if len(middle) != 1 or not np.isfinite(final).all() or not np.isfinite(middle[0]).all():
        raise ValueError("The model did not return finite product representations")
    return middle[0], final


def family_text(catalog, family, locale):
    caption = catalog.nodes[family].get(locale)
    if not caption:
        return None
    parent = family.rpartition("/")[0]
    context = catalog.nodes[parent].get(locale)
    return f"{caption}. {context}" if context else caption


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=40)
    update_current(phase="Loading the allowlisted base model for catalog family representations")
    adapter = config.get("adapter")
    directory = verify_checkpoint(adapter) if adapter else None
    if directory and read_json(directory / "training.json")["model_revision"] != progress["model"]["revision"]:
        raise ValueError("The retrieval adapter belongs to a different model revision")
    catalog, _, model = load_components(progress, directory.as_posix() if directory else None)
    families = sorted({leaf.rpartition("/")[0] for leaf in catalog.leaves})
    candidates = [(family, locale, text) for locale in config["locales"] for family in families
                  if (text := family_text(catalog, family, locale))]
    if not candidates:
        raise ValueError("The selected catalog locales contain no product families")
    ids, locales, middle_vectors, final_vectors = [], [], [], []
    last_report = started
    width = config["batch_width"]
    for index in range(0, len(candidates), width):
        if monotonic() > stop:
            break
        cohort = candidates[index:index + width]
        middle, final = representations(model, [row[2] for row in cohort],
                                        middle_layer=config["middle_layer"], max_tokens=config["max_tokens"])
        ids.extend(row[0] for row in cohort)
        locales.extend(row[1] for row in cohort)
        middle_vectors.append(middle.astype(np.float16))
        final_vectors.append(final.astype(np.float16))
        if monotonic() - last_report > 25:
            last_report = monotonic()
            update_current(phase=f"Encoded {len(ids):,} catalog family names across {len(set(locales))} languages",
                           hill_metrics={"catalog representations": len(ids), "distinct families": len(set(ids))},
                           device=model.device)
    if not ids:
        raise TimeoutError("The bounded model run produced no catalog family representations")
    path = FOLDER / f"{config['id']}-vectors.npz"
    with path.open("xb") as output:
        np.savez(output, paths=np.asarray(ids), locales=np.asarray(locales),
                 middle=np.concatenate(middle_vectors), final=np.concatenate(final_vectors))
    report = {"vectors": {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)},
              "catalog_version": catalog.version, "catalog_sha256": digest(CATALOG),
              "records": len(ids), "target_records": len(candidates), "complete": len(ids) == len(candidates),
              "distinct_families": len(set(ids)), "language_counts": Counter(locales),
              "middle_layer": config["middle_layer"], "feature_size": final_vectors[0].shape[1],
              "definition": "Mean of valid catalog caption and level-2 context tokens, L2 normalized.",
              "max_tokens": config["max_tokens"], "model_revision": progress["model"]["revision"], "adapter": adapter,
              "seconds": monotonic() - started}
    receipt = FOLDER / f"{config['id']}.json"
    write_json(receipt, report)
    update_current(phase=f"Saved {len(ids):,} measured family representations", device=model.device,
                   hill_metrics={"catalog representations": len(ids), "distinct families": len(set(ids))},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)})


if __name__ == "__main__":
    main()
