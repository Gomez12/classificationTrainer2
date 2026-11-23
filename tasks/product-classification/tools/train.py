"""Train a small LoRA adapter on registered catalog option ranking."""

import argparse
from datetime import datetime, timedelta, timezone
from importlib import import_module
from math import isfinite
from pathlib import Path
import random
import re
from collections import Counter
import sys
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter

TASK = Path(__file__).resolve().parents[1]
ROOT = TASK.parents[1]
BUNDLE = TASK / "deliverables/agenttrained"
TRAINING = TASK / "datasets/syntheticdata/v1.jsonl"
sys.path[:0] = [str(ROOT), str(BUNDLE)]
from framework.datasets.registry import read_jsonl, validate_split_groups
from framework.methodology.state import digest, read_json, write_json
from binary_options import binary_messages, token_ids
from catalog_branch import BranchChoices
from choice_fit_state import restore_fit_state, save_fit_state
from native_review import registered_native_annotations
from reviewed_training_mix import NATURAL_PROFILE, reviewed_row
from role_training import role_loss, role_schedule
from runtime.classifier import Classifier
from runtime.ingest import normalized
from runtime.semantic import ABSTAIN, CHOICES, messages
from title_retrieval import search_view


def adapter_targets(layers, feed_forward_layers=()):
    for selected in (layers, feed_forward_layers):
        if len(set(selected)) != len(selected) or any(layer < 0 for layer in selected):
            raise ValueError("LoRA layer selections must contain distinct nonnegative indices")
    if not layers:
        raise ValueError("LoRA training requires at least one attention layer")
    indices = "|".join(map(str, layers))
    indices = f"(?:{indices})" if len(layers) > 1 else indices
    attention = rf"{indices}\.self_attn\.(q_proj|v_proj)"
    if not feed_forward_layers:
        return rf".*layers\.{attention}"
    feed_forward = "|".join(map(str, feed_forward_layers))
    return rf".*layers\.(?:{attention}|(?:{feed_forward})\.feed_forward\.(?:w1|w2|w3))"


def training_inventory(dataset, private_manifest_sha256=None):
    manifest = dataset.with_suffix(".manifest.json")
    metadata = read_json(manifest)
    if metadata["split"] != "train" or metadata["sha256"] != digest(dataset):
        raise ValueError("Training data differ from the registered training split")
    if private_manifest_sha256 and (
            not dataset.resolve().is_relative_to(ROOT / ".artifacts")
            or not manifest.resolve().is_relative_to(ROOT / ".artifacts")
            or digest(manifest) != private_manifest_sha256
            or metadata.get("storage") != "private_local"
            or metadata.get("local_path") != dataset.resolve().relative_to(ROOT).as_posix()):
        raise ValueError("The private training manifest must match the sealed local artifact")
    rows = read_jsonl(dataset)
    validation = read_jsonl(TASK / "datasets/checkdata/goldensynthetic/v1.jsonl")
    protected_path = TASK / "datasets/checkdata/golden/verified.jsonl"
    protected = read_jsonl(protected_path) if protected_path.exists() else []
    validate_split_groups({"train": rows, "development": validation, "protected": protected},
                          lambda row: (row["group"], row["evidence_key"]))
    if dataset.resolve() != TRAINING.resolve():
        synthetic = TASK / "datasets/checkdata/goldensynthetic"
        evaluation = [row for file in synthetic.glob("*.jsonl") if "replay" not in file.stem
                      for row in read_jsonl(file)]
        validate_split_groups({"train": rows, "evaluation": evaluation + protected},
                              lambda row: (row.get("group"), row.get("evidence_key")))
        native_labels = list(registered_native_annotations(TASK))

        def families(examples):
            names = {family for row in examples for family in row.get("catalog_families", [])}
            names.update(row["catalog_family"] for row in examples if row.get("catalog_family"))
            names.update(row["expected"].rsplit("/", 1)[0] for row in examples if row.get("expected"))
            return names

        if families(rows) & families(evaluation + protected + native_labels):
            raise ValueError("Alternate training examples overlap reserved evaluation families")
        if private_manifest_sha256:
            native_keys = {key for row in native_labels
                           for name in ("group_sha256", "evidence_sha256", "evaluation_group") if (key := row.get(name))}
            if any({row["group"], row["evidence_key"]} & native_keys for row in rows):
                raise ValueError("Natural training evidence overlaps registered native evaluation")
    non_synthetic = [row for row in rows if row["label_status"] != "synthetic"]
    if non_synthetic and (not private_manifest_sha256 or any(not reviewed_row(row) for row in non_synthetic)):
        raise ValueError("Natural evidence requires an explicit private training receipt")
    if private_manifest_sha256 and (
            len(rows) != metadata["records"] or len(non_synthetic) != metadata["natural_records"]
            or any(len({row[key] for row in rows}) != len(rows) for key in ("group", "id", "evidence_key"))):
        raise ValueError("Natural curriculum counts or group identities changed")
    return rows, metadata


def withhold_verified_choice(candidates, expected, catalog, width):
    original = candidates[:width]
    if expected is None or len(original) != width or expected not in dict(original):
        return original

    def labels(leaf):
        return tuple(catalog.nodes[leaf].get(locale, "").strip().casefold() for locale in ("nl-NL", "en"))

    exact_labels = labels(expected)
    remaining = [entry for entry in original if entry[0] != expected]
    if any(labels(leaf) == exact_labels for leaf, _ in remaining):
        return original
    seen = {leaf for leaf, _ in original}
    replacement = next((entry for entry in candidates[width:]
                        if entry[0] not in seen and labels(entry[0]) != exact_labels), None)
    return remaining + [replacement] if replacement else original


def ranking_example(classifier, product, row, deployment_search, rng, render_messages=messages,
                    require_supported=False, withhold_expected=False, preserve_original=False, prepare_pair=False,
                    reverse_order=False):
    search = deployment_search or classifier.search
    expected = row["expected"]
    width = classifier.config["hybrid_limit"] if deployment_search else 8
    if hasattr(search, "retrieve_product"):
        limit = width * 2 if withhold_expected and not preserve_original else width
        candidates = search.retrieve_product(product, limit)
        if withhold_expected and preserve_original and len(candidates) == width:
            candidates = candidates + search.retrieve_product(product, width * 2)
    elif search:
        candidates = search.retrieve(product.evidence, 8, product.language)
    else:
        candidates = classifier.catalog.retrieve(product.evidence, 6, True)
    original = candidates[:width]
    if require_supported and (len(original) < 2 or expected is not None and expected not in dict(original)):
        raise ValueError("The pinned ranking no longer supports the audited training example")
    candidates = (withhold_verified_choice(candidates, expected, classifier.catalog, width)
                  if withhold_expected else original)
    ranked = model_paths = [path for path, _ in candidates]
    adjustments = None
    if deployment_search:
        if not candidates:
            candidates = [(leaf, classifier.config["minimum_retrieval_score"])
                          for leaf in rng.sample([path for path in classifier.catalog.leaves if path != expected], 4)]
        top_score = max(value for _, value in candidates)
        rng.shuffle(candidates)
        model_paths = [path for path, _ in candidates]
        adjustments = [classifier.config["fusion_lexical_weight"] * (value - top_score) for _, value in candidates]
        adjustments.append(-min(classifier.config["fusion_abstain_bias_cap"],
                                classifier.config["fusion_abstain_bias_scale"] * top_score))
    else:
        if expected and expected not in ranked:
            model_paths = ranked[:max(5, len(ranked) - 1)] + [expected]
        if len(model_paths) < 2:
            model_paths = list(dict.fromkeys(model_paths + rng.sample(list(classifier.catalog.leaves), 4)))
        rng.shuffle(model_paths)
    options = CHOICES[:len(model_paths)] + ABSTAIN
    correct = options[model_paths.index(expected)] if expected in model_paths else ABSTAIN
    purpose = "supported" if correct != ABSTAIN else "missing_expected" if expected else "insufficient"
    conversation = render_messages(classifier.instructions, product.evidence, classifier.catalog, model_paths)
    paired = None
    if prepare_pair and purpose == "supported" and len(original) == width:
        expanded = original + deployment_search.retrieve_product(product, width * 2)
        alternate = withhold_verified_choice(expanded, expected, classifier.catalog, width)
        if expected not in dict(alternate):
            paths = model_paths.copy()
            paths[model_paths.index(expected)] = alternate[-1][0]
            paired = render_messages(classifier.instructions, product.evidence, classifier.catalog, paths)
    if reverse_order and len(model_paths) > 1:
        paired = render_messages(classifier.instructions, product.evidence, classifier.catalog, model_paths[::-1])
    return (conversation, [classifier.model.tokens[letter] for letter in options], options.index(correct),
            adjustments, purpose, paired)


def entailment_example(classifier, row, answer_tokens):
    candidate = row["candidate"]
    supported = row["supported"]
    if (not row["model_evidence"] or type(supported) is not bool
            or candidate.count("/") != 3 or candidate not in classifier.catalog.nodes
            or supported != (candidate == row["expected"])):
        raise ValueError("Invalid synthetic support label or catalog candidate")
    entry = {"dutch": classifier.catalog.labels(candidate, "nl-NL")[1:],
             "english": classifier.catalog.labels(candidate, "en")[2:]}
    conversation = binary_messages(row["model_evidence"], entry)
    return conversation, answer_tokens, 0 if supported else 1, None, row["contrast"]


def sealed_runtime(args, rows):
    from archive_trial import reader
    from framework.release_management.releases import verify
    from golden_inputs import supplier_products

    manifest = verify(args.bundle)
    if digest(args.bundle / "manifest.json") != args.bundle_sha256:
        raise ValueError("The package differs from the selected training runtime")
    package = "supervised_series_training_runtime"
    parse_file = reader(args.bundle, package)
    classifier = import_module(f"{package}.classifier").Classifier(args.bundle, args.model_dir,
                                                                   args.device, method=args.retrieval)
    if (classifier.manifest != manifest or not classifier.article_series_review
            or classifier.method != "semantic-fusion"):
        raise ValueError("Expected the sealed series release and its production search recipe")
    with TemporaryDirectory(dir=args.output.parent) as folder:
        products = supplier_products([row for row in rows if row["label_status"] == "synthetic"],
                                     Path(folder), parse_file)
    if args.reviewed_natural_manifest_sha256:
        product_type = import_module(f"{package}.ingest").Product
        for row in rows:
            if reviewed_row(row):
                if row["expected"] not in classifier.catalog.nodes:
                    raise ValueError("The reviewed natural label is outside the official catalog")
                products[row["id"]] = product_type(row["source"], f"group:{row['group']}", row["group"], None,
                                                   row["model_evidence"], row["language"])
    formatter = import_module(f"{package}.semantic").messages
    if args.deployment_search in {"sealed_machine", "sealed_role"}:
        machine_search = import_module(f"{package}.machine_function_search").MachineFunctionSearch
        def search_type(lexical):
            sealed = machine_search(classifier.catalog, lexical)
            if args.deployment_search == "sealed_machine":
                return sealed
            from role_expansion_search import ROLE_REPLACEMENT_MODE, RoleExpansionSearch

            role = RoleExpansionSearch(classifier.catalog, lexical, ROLE_REPLACEMENT_MODE)
            return role.attach(sealed, training_tail=True)
    elif args.deployment_search == "sealed_xml":
        xml_search = import_module(f"{package}.xml_context_search").XMLContextSearch
        search_type = lambda lexical: xml_search(lexical, "xml_rank_article_fields")
    else:
        search_type = import_module(f"{package}.article_series_policy").ArticleSeriesSearch
    return classifier, products, formatter, search_type


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dataset", type=Path, default=TRAINING)
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    parser.add_argument("--bundle-sha256")
    parser.add_argument("--objective", choices=("candidate_choice", "candidate_entailment", "catalog_branch"),
                        default="candidate_choice")
    parser.add_argument("--adapter-path", type=Path, help="Resume from an adapter checkpoint")
    parser.add_argument("--training-offset", type=int, default=0)
    parser.add_argument("--retain-fit-state", action="store_true")
    parser.add_argument("--restore-fit-state", type=Path)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--seed", type=int, default=14027)
    parser.add_argument("--learning-rate", type=float, default=0.00035)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-attention-layers", type=int, nargs="+", default=[22])
    parser.add_argument("--lora-feed-forward-layers", type=int, nargs="+", default=[])
    parser.add_argument("--retrieval", choices=("semantic-fuzzy", "semantic-fusion"), default="semantic-fuzzy")
    parser.add_argument("--deployment-search", choices=("baseline", "role_keep4", "sealed_series", "sealed_xml", "sealed_machine", "sealed_role"))
    parser.add_argument("--natural-every", type=int, default=0)
    parser.add_argument("--reviewed-natural-manifest-sha256")
    parser.add_argument("--matched-entailment-controls", type=int, default=0)
    parser.add_argument("--matched-entailment-gap", type=float, default=1.5)
    parser.add_argument("--matched-entailment-weight", type=float, default=0.35)
    parser.add_argument("--withhold-expected-every", type=int, default=0)
    parser.add_argument("--withhold-distinct", action="store_true")
    parser.add_argument("--target-gap-weight", type=float, default=0.0)
    parser.add_argument("--positive-target-gap", type=float, default=1.5)
    parser.add_argument("--abstain-target-gap", type=float, default=2.0)
    parser.add_argument("--counterfactual-weight", type=float, default=0.0)
    parser.add_argument("--counterfactual-review-weight", type=float, default=0.0)
    parser.add_argument("--counterfactual-gap", type=float, default=1.75)
    parser.add_argument("--counterfactual-every", type=int, default=2)
    parser.add_argument("--role-every", type=int, default=0)
    parser.add_argument("--role-weight", type=float, default=0.5)
    parser.add_argument("--role-gap", type=float, default=1.25)
    parser.add_argument("--order-consistency-weight", type=float, default=0.0)
    parser.add_argument("--order-consistency-every", type=int, default=2)
    parser.add_argument("--deadline", type=float)
    parser.add_argument("--wall-deadline", type=datetime.fromisoformat)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    if args.lora_rank < 1:
        parser.error("--lora-rank must be positive")
    target_pattern = adapter_targets(args.lora_attention_layers, args.lora_feed_forward_layers)
    geometry = {"rank": args.lora_rank, "attention_layers": args.lora_attention_layers}
    if args.lora_feed_forward_layers:
        geometry["feed_forward_layers"] = args.lora_feed_forward_layers
    if args.deployment_search and args.retrieval != "semantic-fusion":
        parser.error("--deployment-search requires the semantic-fusion training recipe")
    binary = args.objective == "candidate_entailment"
    branch = args.objective == "catalog_branch"
    matched_controls = args.matched_entailment_controls
    if matched_controls and (not binary or matched_controls < 2 or args.natural_every or args.adapter_path
                             or not isfinite(args.matched_entailment_gap) or args.matched_entailment_gap <= 0
                             or not isfinite(args.matched_entailment_weight) or args.matched_entailment_weight < 0):
        parser.error("Matched entailment needs a fresh binary fit and a valid review interval, gap and weight")
    counterfactual = args.counterfactual_weight > 0
    review_pair_weight = args.counterfactual_review_weight
    role_controls = None
    if args.role_every:
        if (args.role_every < 2 or args.deployment_search != "sealed_machine" or binary or branch
                or args.withhold_expected_every or args.target_gap_weight
                or not isfinite(args.role_weight) or args.role_weight < 0
                or not isfinite(args.role_gap) or args.role_gap <= 0):
            parser.error("Role reversal needs an audited sealed choice recipe and finite training controls")
        role_controls = {"every": args.role_every, "weight": args.role_weight, "gap": args.role_gap}
    order_fit = args.order_consistency_weight > 0
    if (not isfinite(args.order_consistency_weight) or args.order_consistency_weight < 0
            or args.order_consistency_every < 1
            or order_fit and (args.deployment_search != "sealed_machine" or binary or branch or counterfactual
                             or role_controls or args.withhold_expected_every or args.target_gap_weight)):
        parser.error("Option order consistency requires its own audited sealed choice training recipe")
    gap_controls = (args.target_gap_weight, args.positive_target_gap, args.abstain_target_gap)
    if (not all(map(isfinite, gap_controls)) or args.target_gap_weight < 0
            or min(args.positive_target_gap, args.abstain_target_gap) <= 0
            or (args.target_gap_weight and (binary or branch))):
        parser.error("Target gaps require finite positive choice margins and a nonnegative penalty weight")
    if binary and args.deployment_search:
        parser.error("Candidate entailment uses the predeclared candidate pairs")
    if not isfinite(review_pair_weight) or review_pair_weight < 0 or (review_pair_weight and not counterfactual):
        parser.error("A matched review loss requires counterfactual choice training and a finite weight")
    if (not isfinite(args.counterfactual_weight) or not isfinite(args.counterfactual_gap)
            or args.counterfactual_weight < 0 or args.counterfactual_gap <= 0 or args.counterfactual_every < 1
            or counterfactual and (binary or branch or args.deployment_search not in {"sealed_machine", "sealed_role"}
                                   or args.withhold_expected_every or args.target_gap_weight)):
        parser.error("Counterfactual pairing needs an independent sealed choice-training recipe and valid controls")
    if branch and (args.deployment_search != "sealed_machine" or args.withhold_expected_every):
        parser.error("Branch training requires the sealed article parser and ordinary audited labels")
    if args.natural_every and (args.natural_every < 2 or not (args.deployment_search or binary)):
        parser.error("--natural-every requires deployment search or candidate entailment and an interval of at least two")
    repeats_withheld = args.withhold_expected_every and not args.withhold_distinct
    if args.withhold_distinct and not args.withhold_expected_every:
        parser.error("Distinct withholding needs a withholding interval")
    if args.withhold_expected_every and (args.withhold_expected_every < 2 or binary or args.deployment_search not in
                                         ({"sealed_xml", "sealed_machine", "sealed_role"} if args.withhold_distinct else {"sealed_xml"})):
        parser.error("Withholding verified options requires a supported sealed choice recipe and an interval of at least two")
    if args.training_offset < 0 or (args.training_offset and (not args.adapter_path or repeats_withheld)):
        parser.error("A positive training offset requires a resumed adapter without withheld repeats")
    if args.restore_fit_state and not (args.adapter_path and args.training_offset):
        parser.error("Restoring optimizer state requires its adapter and training offset")
    if args.retain_fit_state and repeats_withheld:
        parser.error("This resumable choice recipe requires a distinct next training sample")
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    natural_manifest = args.reviewed_natural_manifest_sha256
    if natural_manifest and (
            args.objective != "candidate_choice" or args.deployment_search != "sealed_role"
            or args.natural_every < 2 or args.adapter_path or role_controls or repeats_withheld):
        parser.error("Reviewed natural choice training requires a new sealed-role fit with distinct sampling")
    rows, metadata = training_inventory(args.dataset, natural_manifest)
    if any(row.get("role_contrast") for row in rows) != bool(role_controls):
        parser.error("Use the matched role objective only with its audited role curriculum")
    if args.deployment_search == "sealed_role" and metadata.get("ranking") != "sealed_role":
        parser.error("The role choice recipe needs a dataset audited with the same retrieval policy")
    rng = random.Random(args.seed)
    withheld_rng = random.Random(args.seed + 1)
    torch.manual_seed(args.seed)
    packaged = args.deployment_search in {"sealed_series", "sealed_xml", "sealed_machine", "sealed_role"}
    products = None
    formatter = messages
    if packaged:
        if not args.bundle_sha256 or args.policy:
            parser.error("Sealed deployment search requires a pinned bundle and its original policy")
        classifier, products, formatter, search_type = sealed_runtime(args, rows)
    else:
        classifier = Classifier(args.bundle, args.model_dir, args.device, method=args.retrieval, policy=args.policy)
    if (binary or branch or natural_manifest) and (metadata["catalog_version"] != classifier.catalog.version
                               or metadata["catalog_sha256"] != classifier.manifest["catalog"]["sha256"]):
        raise ValueError("Training labels belong to a different official catalog")
    if role_controls:
        if metadata["catalog_version"] != classifier.catalog.version:
            raise ValueError("The role curriculum references a different official catalog")
        schedule_rows, role_groups = role_schedule(rows, classifier.catalog, classifier.config["hybrid_limit"],
                                                  args.seed + 14)
    else:
        schedule_rows, role_groups = rows, ()
    classifier.warm()
    model = classifier.model
    answer_tokens = tuple(token_ids(model.tokenizer, answer) for answer in ("Yes", "No")) if binary else None
    branch_choices = BranchChoices(classifier.catalog, model.tokenizer) if branch else None
    if packaged:
        deployment_search = search_type(classifier.search)
    else:
        deployment_search = (search_view(classifier.catalog, classifier.search, args.deployment_search)
                             if args.deployment_search else None)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.adapter_path:
        base = PeftModel.from_pretrained(model.model, args.adapter_path, local_files_only=True, is_trainable=True)
    else:
        matched = [name for name, _ in model.model.named_modules() if re.fullmatch(target_pattern, name)]
        expected_projections = 2 * len(args.lora_attention_layers) + 3 * len(args.lora_feed_forward_layers)
        if len(matched) != expected_projections:
            raise ValueError("The pinned model does not have all requested LoRA projections")
        base = get_peft_model(model.model, LoraConfig(
            r=args.lora_rank, lora_alpha=2 * args.lora_rank, target_modules=target_pattern,
            lora_dropout=0.0, task_type="CAUSAL_LM",
        ))
    base.train()
    trainable = [parameter for parameter in base.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate)
    history = []
    start = perf_counter()
    # Start with one variant per product, then shuffle additional formatting variants.
    key = "pair_id" if binary else "evidence_key"
    unique = list({row[key]: row for row in reversed(schedule_rows)}.values())
    natural_profile = NATURAL_PROFILE if natural_manifest else "teacher-authored-natural-training"
    if not natural_manifest:
        rng.shuffle(unique)
    natural = [row for row in unique if row.get("source_profile") == natural_profile]
    ordinary = [row for row in unique if row.get("source_profile") != natural_profile]
    if natural_manifest:
        rng.shuffle(ordinary)
        random.Random(args.seed + 9).shuffle(natural)
        if args.steps // args.natural_every > len(natural) or args.steps > len(ordinary):
            parser.error("The mixed pilot needs unique reviewed and synthetic examples for all scheduled steps")
    if args.natural_every and (not natural or not ordinary):
        parser.error("The training inventory needs both authored and catalog-derived examples")
    matched_entailment = None
    if matched_controls:
        from matched_entailment import contrast_loss, schedule
        matched_entailment = schedule(unique, rng, matched_controls)
    fit_recipe = {
        "dataset_sha256": metadata["sha256"], "bundle_sha256": args.bundle_sha256, "device": model.device,
        "seed": args.seed, "objective": args.objective, "retrieval": args.retrieval,
        "deployment_search": args.deployment_search, "learning_rate": args.learning_rate,
        "natural_every": args.natural_every, "target_gap_controls": gap_controls,
    }
    if natural_manifest:
        fit_recipe["reviewed_natural_manifest_sha256"] = natural_manifest
    if args.withhold_distinct:
        fit_recipe["distinct_withhold_interval"] = args.withhold_expected_every
    if counterfactual:
        fit_recipe["counterfactual"] = {
            "weight": args.counterfactual_weight, "gap": args.counterfactual_gap, "every": args.counterfactual_every,
        }
    if review_pair_weight:
        fit_recipe["counterfactual_review_weight"] = review_pair_weight
    if role_controls:
        fit_recipe["role_contrast"] = role_controls
    if order_fit:
        fit_recipe["order_consistency"] = {"weight": args.order_consistency_weight,
                                           "every": args.order_consistency_every}
    if matched_entailment:
        fit_recipe["matched_entailment"] = {"control_every": matched_controls,
                                            "gap": args.matched_entailment_gap,
                                            "weight": args.matched_entailment_weight}
    if args.restore_fit_state:
        restore_fit_state(torch, args.restore_fit_state, optimizer, rng, model.device, fit_recipe,
                          args.training_offset)

    def checkpoint(step, index):
        destination = args.output / f"step-{step:03}"
        base.save_pretrained(destination, safe_serialization=True)
        if args.retain_fit_state:
            save_fit_state(torch, destination, optimizer, rng, model.device, fit_recipe, index)

    def choice_scores(conversation, tokens):
        encoded = model.encode(conversation)
        scores = base(**encoded, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        return torch.stack([scores[group].max() for group in tokens]).unsqueeze(0)

    def entailment_scores(row):
        conversation, tokens, *_ = entailment_example(classifier, row, answer_tokens)
        return choice_scores(conversation, tokens)

    targets, branch_targets = Counter(), Counter()
    training_index = args.training_offset
    last_supported = None
    encountered = set()
    encountered_groups = set()
    paired_role_groups = set()
    natural_encountered = set()
    for step in range(1, args.steps + 1):
        elapsed_limit = args.deadline is not None and monotonic() >= args.deadline - 12
        wall_limit = (args.wall_deadline is not None
                      and datetime.now(timezone.utc) >= args.wall_deadline - timedelta(seconds=12))
        if elapsed_limit or wall_limit:
            if history and (step - 1) % 6:
                checkpoint(step - 1, training_index)
            break
        repeat = bool(last_supported and repeats_withheld and step % args.withhold_expected_every == 0)
        role_group = None
        entailment_unit = None
        if repeat:
            row = last_supported
        else:
            training_index += 1
            stratum_index = training_index
            if matched_entailment:
                entailment_unit = matched_entailment(training_index)
            if role_controls:
                role_count, remainder = divmod(training_index, role_controls["every"])
                if remainder == 0:
                    role_group = role_groups[(role_count - 1) % len(role_groups)]
                stratum_index -= role_count
            if role_group or entailment_unit:
                row = None
            elif natural_manifest:
                natural_step, remainder = divmod(stratum_index, args.natural_every)
                row = ordinary[stratum_index - 1] if remainder else natural[natural_step - 1]
            elif args.natural_every:
                authored_steps = stratum_index // args.natural_every
                is_authored = stratum_index % args.natural_every == 0
                samples = natural if is_authored else ordinary
                stratum_index = authored_steps if is_authored else stratum_index - authored_steps
                row = samples[(stratum_index - 1) % len(samples)]
            else:
                row = (unique[stratum_index - 1] if stratum_index <= len(unique) else rng.choice(schedule_rows))
        withheld = repeat or bool(args.withhold_distinct and row["expected"]
                                  and stratum_index % args.withhold_expected_every == 0)
        paired = None
        if entailment_unit:
            targets["matched_updates" if len(entailment_unit) == 2 else "review_updates"] += 1
            encountered_groups.add(entailment_unit[0]["group"])
            for observation in entailment_unit:
                targets[observation["contrast"]] += 1
        elif role_group:
            targets["role_pairs"] += 1
            targets["role_controls"] += len(role_group) == 3
            paired_role_groups.add(role_group[0]["group"])
        elif binary:
            conversation, candidate_tokens, index, adjustments, purpose = entailment_example(classifier, row, answer_tokens)
        elif branch_choices:
            product = products[row["id"]]
            expected = row["expected"]
            if expected and expected not in classifier.catalog.nodes:
                raise ValueError("The branch training label is outside the official catalog")
            conversation, candidate_tokens, index, adjustments, purpose = branch_choices.example(product, expected)
            branch_targets[branch_choices.paths[index] or "review"] += 1
        else:
            product = products[row["id"]] if products is not None else normalized(row["input"], "synthetic-training", row["id"])
            conversation, candidate_tokens, index, adjustments, purpose, paired = ranking_example(
                classifier, product, row, deployment_search, withheld_rng if repeat else rng, formatter,
                require_supported=args.deployment_search in {"sealed_xml", "sealed_machine", "sealed_role"},
                withhold_expected=withheld, preserve_original=args.withhold_distinct,
                prepare_pair=counterfactual and stratum_index % args.counterfactual_every == 0,
                reverse_order=order_fit and stratum_index % args.order_consistency_every == 0,
            )
        if row is not None:
            targets[purpose] += 1
            targets["authored"] += row.get("source_profile") == "teacher-authored-natural-training"
            if row.get("source_profile") == NATURAL_PROFILE:
                natural_encountered.add(row["group"])
        if args.withhold_expected_every:
            targets["withholding_attempts"] += withheld
            if purpose == "supported" and not withheld:
                last_supported = row
            encountered.add(row["evidence_key"])
            encountered_groups.add(row["group"])
        optimizer.zero_grad(set_to_none=True)
        if entailment_unit:
            loss, entailment_separation = contrast_loss(torch, entailment_unit, entailment_scores,
                                                        args.matched_entailment_gap, args.matched_entailment_weight)
        elif role_group:
            loss, role_margins = role_loss(torch, role_group, products, classifier, formatter, choice_scores,
                                           CHOICES + ABSTAIN, role_controls, args.seed + training_index)
        else:
            raw = choice_scores(conversation, candidate_tokens)
            weights = raw
            if adjustments is not None:
                weights = weights + torch.tensor(adjustments, dtype=weights.dtype, device=model.device)
            target = torch.tensor([index], device=model.device)
            loss = torch.nn.functional.cross_entropy(weights, target)
        if paired is not None:
            alternative = choice_scores(paired, candidate_tokens)
            if order_fit:
                aligned = torch.cat((alternative[:, :-1].flip(-1), alternative[:, -1:]), dim=-1)
                relative_raw = raw[:, :-1] - raw[:, -1:]
                relative_aligned = aligned[:, :-1] - aligned[:, -1:]
                consistency = torch.nn.functional.smooth_l1_loss(relative_raw, relative_aligned)
                reverse_weights = aligned + (weights - raw)
                reverse_loss = torch.nn.functional.cross_entropy(reverse_weights, target)
                loss = (loss + reverse_loss) / 2 + args.order_consistency_weight * consistency
                targets["order_pairs"] += 1
            else:
                true_gap = raw[0, index] - raw[0, -1]
                false_gap = alternative[0, :-1].max() - alternative[0, -1]
                delta = true_gap - false_gap
                loss = loss + args.counterfactual_weight * torch.relu(args.counterfactual_gap - delta)
                if review_pair_weight:
                    paired_weights = alternative + (weights - raw)
                    review_target = torch.tensor([paired_weights.size(-1) - 1], device=weights.device)
                    review_loss = torch.nn.functional.cross_entropy(paired_weights, review_target)
                    loss = (loss + review_pair_weight * review_loss) / (1.0 + review_pair_weight)
                    targets["paired_review_labels"] += 1
                targets["counterfactual_pairs"] += 1
        if args.target_gap_weight:
            opposing = torch.cat((weights[0, :index], weights[0, index + 1:]))
            gap = weights[0, index] - opposing.max()
            minimum = args.positive_target_gap if purpose == "supported" else args.abstain_target_gap
            loss = loss + args.target_gap_weight * torch.relu(minimum - gap)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        event = {"step": step, "loss": float(loss.detach()), "elapsed_seconds": perf_counter() - start}
        if natural_manifest:
            event["evidence_origin"] = "reviewed-natural" if row.get("source_profile") == NATURAL_PROFILE else "synthetic"
        if paired is not None:
            if order_fit:
                event["option_order_loss"] = float(consistency.detach())
            else:
                event["counterfactual_delta"] = float(delta.detach())
                if review_pair_weight:
                    event["counterfactual_review_loss"] = float(review_loss.detach())
        if role_group:
            event["role_margins"] = role_margins
        if entailment_unit:
            event.update(entailment_separation=entailment_separation, example=entailment_unit[0]["id"],
                         contrasts=[row["contrast"] for row in entailment_unit])
        if args.withhold_expected_every:
            event.update(purpose=purpose, withholding_attempted=withheld, unique_examples=len(encountered),
                         unique_groups=len(encountered_groups))
        history.append(event)
        if step % 6 == 0 or step == args.steps:
            checkpoint(step, training_index)
        write_json(args.output / "progress.json", {
            "seed": args.seed, "device": model.device, "steps": args.steps, "history": history,
            "trainable_parameters": sum(parameter.numel() for parameter in trainable),
            "training_sha256": metadata["sha256"],
            "training_records": len(rows), "retrieval": args.retrieval, "learning_rate": args.learning_rate,
            "objective": args.objective,
            "deployment_search": args.deployment_search, "natural_every": args.natural_every, "targets": dict(targets),
            "bundle_sha256": args.bundle_sha256, "training_offset": args.training_offset,
            **({"reviewed_natural_examples": len(natural_encountered)} if natural_manifest else {}),
            **({"fit_state": "resumed" if args.restore_fit_state else "retained"} if args.retain_fit_state else {}),
            **({"lora_geometry": geometry} if not args.adapter_path else {}),
            **({"target_gap": {"weight": args.target_gap_weight, "supported": args.positive_target_gap,
                               "abstain": args.abstain_target_gap}} if args.target_gap_weight else {}),
            **({"withhold_expected_every": args.withhold_expected_every,
                "unique_examples": len(encountered), "unique_groups": len(encountered_groups)}
               if args.withhold_expected_every else {}),
            **({"withhold_distinct": True} if args.withhold_distinct else {}),
            **({"branch_targets": dict(branch_targets)} if branch else {}),
            **({"counterfactual": fit_recipe["counterfactual"]} if counterfactual else {}),
            **({"role_contrast": {**role_controls, "observed_groups": len(paired_role_groups)}}
               if role_controls else {}),
            **({"order_consistency": fit_recipe["order_consistency"]} if order_fit else {}),
            **({"matched_entailment": {**fit_recipe["matched_entailment"], "groups_seen": len(encountered_groups)}}
               if matched_entailment else {}),
        })
        print(event, flush=True)


if __name__ == "__main__":
    main()
