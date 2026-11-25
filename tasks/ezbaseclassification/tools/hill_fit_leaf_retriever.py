"""Fit exact-leaf contrastive retrieval on guarded positives and related distractors."""

import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
from itertools import islice
from pathlib import Path
from time import monotonic

from breadth_datasets import folding
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import verify_checkpoint
from hill_fit_family_retriever import pooled
from hill_model import assert_inputs, bounded_stop, load_components
from hill_semantic_family_recall import product_text
from hill_semantic_leaf_index import leaf_text
from teacher import FOLDER, PROGRESS, update_current


def inventory(sources, blocked_families, blocked_leaves, catalog, seed, excluded):
    """Stream large archives while retaining at most one representative per unexposed leaf."""
    leaves = set(catalog.leaves)
    recorded, counts = {}, Counter()
    for source in sources:
        for row in normalized_rows(source):
            leaf = row["expected"]
            family = row["group"]
            if family in blocked_families or leaf in blocked_leaves:
                raise ValueError("Protected catalog evidence cannot enter contrastive training")
            counts["source rows"] += 1
            if not leaf or leaf not in leaves or leaf in excluded:
                continue
            if family != leaf.rsplit("/", 1)[0]:
                raise ValueError("Training record is linked to a different catalog family")
            actual = row.get("training_variant") == "native caption corroborated"
            order = (not actual, sha256(f"{seed}|{row['id']}".encode()).digest())
            if leaf not in recorded or order < recorded[leaf][0]:
                recorded[leaf] = (order, row)
    return recorded, counts


def distinct_families(recorded, width):
    groups = defaultdict(list)
    for rank, row in recorded.values():
        groups[row["group"]].append((rank, row))
    ordered = deque(deque(row for _, row in sorted(records)) for _, records in
                    sorted(groups.items(), key=lambda group: min(rank for rank, _ in group[1])))
    while len(ordered) >= width:
        batch = [ordered.popleft() for _ in range(width)]
        yield [track.popleft() for track in batch]
        ordered.extend(track for track in batch if track)


def sibling_index(catalog, allowed, tokenize):
    groups = defaultdict(list)
    captions = {}
    for leaf in sorted(allowed):
        groups[leaf.rsplit("/", 1)[0]].append(leaf)
        values = catalog.nodes[leaf].values()
        captions[leaf] = {folding(text) for text in values}, set(token for text in values for token in tokenize(text))
    return groups, captions


def hard_sibling(leaf, groups, captions):
    names, words = captions[leaf]
    other = [candidate for candidate in groups[leaf.rsplit("/", 1)[0]]
             if candidate != leaf and not names.intersection(captions[candidate][0])]
    return max(other, key=lambda path: (len(words & captions[path][1]) / max(1, len(words | captions[path][1])), path),
               default=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=38)
    directory = verify_checkpoint(config["initial_adapter"])
    prior = read_json(directory / "training.json")
    if prior["model_revision"] != progress["model"]["revision"]:
        raise ValueError("The initial retrieval adapter belongs to another model revision")
    guard = read_json(ROOT / config["guard"])
    blocked_groups = set(guard["family_ids"])
    blocked_leaves = set(guard["blocked_leaves"])
    if any(row["group"] in blocked_groups or row["expected"] in blocked_leaves for row in prior["events"]):
        raise ValueError("The initial adapter has observed protected evidence")
    resumed = prior.get("objective") == "hard-sibling level-four retrieval"
    if resumed and prior["config"]["training"] != config["training"]:
        raise ValueError("A continuation must preserve the exact training archive")
    excluded = {row["expected"] for row in prior.get("leaf_events", [])}
    update_current(phase="Checking the complete eligible corpus before fitting exact catalog leaves")
    pinned, _, model = load_components(progress)
    from peft import PeftModel
    from runtime.catalog import Catalog, terms
    from runtime.role_retrieval import product_fields

    catalog = Catalog(ROOT / config["current_catalog"])
    if catalog.version != progress["catalog_refresh"]["version"]:
        raise ValueError("The training snapshot differs from the current official catalog")
    if model.device != "mps":
        raise RuntimeError("This bounded fit requires the local Metal device")
    recorded, counts = inventory(config["training"], blocked_groups, blocked_leaves, catalog, config["seed"], excluded)
    legal = set(catalog.leaves) - blocked_leaves
    legal = {leaf for leaf in legal if leaf.rsplit("/", 1)[0] not in blocked_groups}
    if not legal <= set(pinned.leaves):
        legal.intersection_update(pinned.leaves)
    groups, names = sibling_index(catalog, legal, terms)
    recorded = {leaf: row for leaf, row in recorded.items() if leaf in legal}
    width = config["batch_width"]
    ready = distinct_families(recorded, width)
    update_current(phase=f"Found {len(recorded):,} guarded exact leaves across the complete training corpus",
                   training={"eligible new leaves": len(recorded), **counts}, device=model.device)
    torch = model.torch
    torch.manual_seed(config["seed"])
    adapted = PeftModel.from_pretrained(model.model, directory, is_trainable=True, local_files_only=True)
    adapted.train()
    parameters = [value for value in adapted.parameters() if value.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config["learning_rate"])
    if resumed:
        if prior["config"]["learning_rate"] != config["learning_rate"]:
            raise ValueError("The continued retrieval optimizer expects the previous learning rate")
        optimizer.load_state_dict(torch.load(directory / "optimizer.pt", map_location="cpu", weights_only=True))
    preceding = prior.get("leaf_events", [])
    offset = prior["optimizer_steps"] if resumed else 0
    events, losses, checkpoints = [], [], {}
    fit_start = monotonic()
    last = fit_start

    def save():
        step = offset + len(losses)
        output = FOLDER / f"{config['id']}-step-{step:04d}"
        adapted.save_pretrained(output, safe_serialization=True)
        torch.save(optimizer.state_dict(), output / "optimizer.pt")
        write_json(output / "training.json",
                   {"config": config, "optimizer_steps": step, "model_revision": progress["model"]["revision"],
                    "objective": "hard-sibling level-four retrieval", "parent": config["initial_adapter"],
                    "events": prior["events"][:len(prior["events"]) - len(preceding)] + preceding + events,
                    "leaf_events": preceding + events, "losses": losses})
        descriptor = {"path": output.relative_to(ROOT).as_posix(), "steps": step,
                      "examples": len(preceding) + len(events),
                      "files": {path.name: digest(path) for path in output.iterdir() if path.is_file()}}
        checkpoints[step] = descriptor
        return descriptor

    for rows in islice(ready, config["maximum_updates"]):
        if monotonic() >= stop:
            break
        locales = [catalog.language(row["fixture_language"], row["expected"]) for row in rows]
        expected = [row["expected"] for row in rows]
        distractors = [hard_sibling(leaf, groups, names) for leaf in expected]
        texts = [product_text(row, product_fields) for row in rows]
        positives = [leaf_text(catalog, leaf, locale) for leaf, locale in zip(expected, locales, strict=True)]
        negatives = [leaf_text(catalog, leaf, locale) for leaf, locale in zip(distractors, locales, strict=True) if leaf]
        optimizer.zero_grad(set_to_none=True)
        embeddings = pooled(model, adapted, texts + positives + negatives, config["max_tokens"])
        similarity = embeddings[:width] @ embeddings[width:].T / config["temperature"]
        wanted = torch.arange(width, device=model.device)
        cross_entropy = torch.nn.functional.cross_entropy
        loss = (cross_entropy(similarity, wanted) + cross_entropy(similarity[:, :width].T, wanted)) / 2
        if not torch.isfinite(loss):
            raise ArithmeticError("The exact-leaf contrastive loss is not finite")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(round(float(loss.detach()), 6))
        events.extend({"id": row["id"], "group": row["group"], "expected": row["expected"],
                       "format": row["format"], "fixture_language": row["fixture_language"], "sibling": sibling,
                       "native": row.get("training_variant") == "native caption corroborated"}
                      for row, sibling in zip(rows, distractors, strict=True))
        if len(losses) % config["checkpoint_every"] == 0:
            save()
        if monotonic() - last >= 25:
            last = monotonic()
            update_current(phase=f"Fitted {len(events):,} guarded level-four retrieval positives",
                           training={"examples_this_run": len(events), "new_positive_leaves": len(events),
                                     "new_positive_families": len({row["group"] for row in events}),
                                     "latest_loss": losses[-1]}, device=model.device)
    if not events:
        raise RuntimeError("No exact-leaf contrastive update completed")
    selected = checkpoints.get(offset + len(losses)) or save()
    elapsed = monotonic() - fit_start
    metrics = {"examples_this_run": len(events), "new_positive_leaves": len(events),
               "new_positive_families": len({row["group"] for row in events}),
               "positive_leaves_total": len(preceding) + len(events), "updates": len(losses),
               "hard_sibling_cases": sum(bool(row["sibling"]) for row in events),
               "native_positive_examples_this_run": sum(row["native"] for row in events),
               "first_loss": losses[0], "last_loss": losses[-1], "examples_per_minute": len(events) * 60 / elapsed}
    path = FOLDER / f"{config['id']}.json"
    write_json(path, {"checkpoint": selected, "checkpoints": checkpoints, "catalog": catalog.version,
                      "training": metrics, "candidate_count": len(recorded), "source_counts": counts,
                      "languages": Counter(row["fixture_language"] for row in events), "seconds": monotonic() - started})
    update_current(phase=f"Saved a contrastive exact-leaf adapter after {len(losses):,} updates",
                   checkpoint=selected, training=metrics, device=model.device,
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)})


if __name__ == "__main__":
    main()
