"""Measure alternate ETIM retrieval views on separate product panels."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest
import json
import re
from pathlib import Path
from time import monotonic

from safetensors import safe_open

from runtime.decisions import CLASS_LIMIT, MAX_CLASS_LIMIT, MultiViewClassSearch, class_prompt, label
from runtime.dense import DenseSearch, fuse_rankings, widen_rankings
from runtime.infer import choice
from runtime.model import ChoiceModel, verify_model_files
from tools.prepare_cases import ARTIFACTS, balanced, read_rows, supplier_pool, write_rows


def read_json(path):
    return json.loads(Path(path).read_bytes())


def save_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=True, indent=2) + "\n")
    pending.replace(path)


def checksum(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def make_panels(catalogs, namespace, seed):
    """Keep all supplier products out of training and separate near-equivalent groups."""
    pool, _ = supplier_pool(catalogs)
    seen = {row["group_id"] for filename in ("protected.jsonl", "reviewed-real.jsonl")
            for row in read_rows(filename)}
    available = [row for row in pool if row["group_id"] not in seen]
    for name, fold in (("dev", "train"), ("frozen", "development")):
        path = ARTIFACTS / f"{namespace}-{name}.jsonl"
        if path.exists():
            raise FileExistsError(path)
        selected = balanced((row for row in available if row["split"] == fold), 160, 1, seed)
        write_rows(path.name, selected)
        print(name, len(selected), len({row["group_id"] for row in selected}),
              len({row["catalog_group"] for row in selected}), checksum(path), flush=True)


def fuse(channels, limit=CLASS_LIMIT):
    scores = Counter()
    for weight, codes in channels:
        for rank, code in enumerate(codes, 1):
            scores[code] += weight / (8 + rank)
    return [code for code, _ in scores.most_common(limit)]


def title(evidence):
    return evidence.partition(" | ")[0][:200]


def model_inputs(config):
    ref = config["models"][0]
    verify_model_files(ref["download_path"], ref["files"])
    model = ChoiceModel(ref["download_path"], config["adapter"])
    model.load_inference_adapter(config["dense_adapter"], "retrieval")
    return model


def stats(rows, arm):
    group_hits = defaultdict(list)
    by_version = defaultdict(Counter)
    counts = Counter()
    for row in rows:
        menu = row["menus"][arm]
        selected = row["predictions"][arm]
        hit = selected == row["class_id"]
        offered = row["class_id"] in menu
        in_tail = offered and menu.index(row["class_id"]) >= CLASS_LIMIT
        group_hits[row["group_id"]].append(hit)
        for values in (counts, by_version[row["version"]]):
            values.update(cases=1, exact=hit, offered=offered, abstained=selected is None,
                          offered_after_64=in_tail, exact_after_64=hit and in_tail)
    return {**counts, "groups": len(group_hits),
            "families": len({row["catalog_group"] for row in rows}),
            "group_exact": sum(sum(x) / len(x) for x in group_hits.values()) / len(group_hits),
            "by_version": dict(by_version)}


def german_aliases(config):
    spec = config["aliases"]
    path = ARTIFACTS / spec["path"]
    if checksum(path) != spec["sha256"]:
        raise ValueError("Alias checksum changed")
    return {
        caption: phrase for caption, phrase in read_json(path)["aliases"].items()
        if len(phrase.split()) <= 9 and not re.search(
            r'[?!"]|\b(?:let|need|means|translate|english|or|no|wir brauchen|bedeutet)\b', phrase, re.I
        )
    }


def german_index(catalogs, config):
    aliases = german_aliases(config)
    documents = {}
    for version, tables in catalogs.items():
        classes = {}
        for code, entry in tables["Class"].items():
            phrase = aliases.get(label(entry, "en"))
            classes[code] = {**entry, "labels": {**entry["labels"], "de": phrase}} if phrase else entry
        documents[version] = {**tables, "Class": classes}
    print("German search aliases after filtering:", len(aliases), flush=True)
    return MultiViewClassSearch(documents)


def checked_rows(spec):
    path = ARTIFACTS / spec["path"]
    if checksum(path) != spec["sha256"]:
        raise ValueError(f'Panel checksum changed: {spec["path"]}')
    return read_rows(spec["path"])


def build_menus(config, catalogs, model, rows, arms):
    releases = {row["version"] for row in rows}
    catalogs = {release: tables for release, tables in catalogs.items() if release in releases}
    lexical = MultiViewClassSearch(catalogs)
    aliases = german_index(catalogs, config) if {"german", "german_prior"}.intersection(arms) else None
    vectors = {}
    manifest = config.get("candidate_manifest")
    if manifest is None:
        manifest = read_json("deliverables/candidate.json")["manifest_sha256"]
    for release in catalogs:
        with safe_open(ARTIFACTS / "webtest-index" / f"{release}.safetensors",
                       framework="pt", device="cpu") as file:
            metadata = file.metadata()
            if metadata["candidate_manifest"] != manifest or metadata["etim_release"] != release:
                raise ValueError(f"Dense index fingerprint differs from the frozen ETIM {release} candidate")
            vectors[release] = file.get_tensor("vectors")
    dense = DenseSearch(model, catalogs, adapter="retrieval", stored_vectors=vectors)
    menus = []
    evidence = [row["evidence"] for row in rows]
    translations = []
    for offset in range(0, len(rows), 20):
        translations.extend(model.search_terms(evidence[offset:offset + 20]))
    values = [(row["version"], row["evidence"]) for row in rows]
    full_dense = dense(values)
    wide = dense(values, limit=MAX_CLASS_LIMIT * 2) if "wide" in arms else full_dense
    title_dense = dense([(v, title(e)) for v, e in values]) if "title_fusion" in arms else full_dense
    translated_dense = (dense([(v, t or title(e)) for (v, e), t in zip(values, translations, strict=True)])
                        if "translated_fusion" in arms else full_dense)
    for row, translated, full, tail, short, english in zip(
        rows, translations, full_dense, wide, title_dense, translated_dense, strict=True
    ):
        release, text = row["version"], row["evidence"]
        current = lexical.lookup(release, text, translated)
        row["translated"] = translated
        candidates = {"baseline": fuse_rankings(current, full)}
        if "wide" in arms:
            lexical_tail = lexical.lookup(release, text, translated, limit=MAX_CLASS_LIMIT)
            candidates["wide"] = widen_rankings(candidates["baseline"], lexical_tail, tail, MAX_CLASS_LIMIT)
        if "title_fusion" in arms:
            candidates["title_fusion"] = fuse([(1.0, current), (.8, full), (.8, short),
                                                (.7, lexical.lookup(release, title(text)))])
        if "translated_fusion" in arms:
            candidates["translated_fusion"] = fuse([(1.0, current), (.75, full), (.60, short), (.85, english)])
        if aliases:
            local = aliases.lookup(release, text) if row["locale"].lower().startswith("de") else []
            fused = fuse([(1, current), (1, full), (1.15, local)]) if local else candidates["baseline"]
            candidates.update(german=fused, german_prior=fused)
        menus.append(candidates)
    return menus


def judge_menus(catalogs, model, rows, arm, prior=0, class_margin=.0625, unknown_bias=0):
    prompts = [(class_prompt(catalogs[row["version"]], row["version"], row["evidence"],
                             row["menus"][arm], row["locale"]), len(row["menus"][arm])) for row in rows]
    batch_size = 4 if any(width > CLASS_LIMIT for _, width in prompts) else 8
    decisions = choice(model, prompts, batch_size=batch_size, rank_prior=prior, unknown_bias=unknown_bias)
    for row, (index, margin) in zip(rows, decisions, strict=True):
        options = row["menus"][arm]
        row.setdefault("predictions", {})[arm] = (
            options[index] if index < len(options) and margin >= class_margin else None
        )


def compare(config, catalogs):
    rows = checked_rows(config["panel"])
    arms = config.get("arms", ["baseline", "title_fusion", "translated_fusion"])
    model = model_inputs(config)
    started = monotonic()
    for row, menu in zip(rows, build_menus(config, catalogs, model, rows, arms), strict=True):
        row["menus"] = menu
    for arm in arms:
        judge_menus(catalogs, model, rows, arm, prior=.55 if arm == "german_prior" else 0)
    seconds = monotonic() - started
    result = {"suite": config["id"], "seconds": seconds, "paired_cases_per_minute": len(rows) * 60 / seconds,
              "metrics": {arm: stats(rows, arm) for arm in arms}, "rows": rows}
    path = ARTIFACTS / f'{config["id"]}.json'
    save_json(path, result)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    catalogs = read_json(ARTIFACTS / "catalogs.json")
    if config.get("make_panels"):
        make_panels(catalogs, config["namespace"], config["seed"])
    if config.get("panel"):
        compare(config, catalogs)


if __name__ == "__main__":
    main()
