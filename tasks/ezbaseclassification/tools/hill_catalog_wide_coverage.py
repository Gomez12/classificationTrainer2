"""Measure leaf-level candidate coverage across the complete versioned catalog."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import normalized_rows, query_weights, WeightedIndex
from catalog_coverage import LOCALIZED, caption_text
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import verify_checkpoint
from hill_model import assert_inputs, bounded_stop
from hill_native_retrieval import merge_menu
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, update_current


ORDER_FIELDS = {caption_text(labels[2]) for labels in LOCALIZED.values()}
ASSORTMENT_FIELDS = {caption_text(labels[1]) for labels in LOCALIZED.values()}


class CatalogAnchor:
    """Require independent item and full assortment fields for a unique path."""

    def __init__(self, catalog, title_fields, description_fields):
        self.titles = {caption_text(field) for field in title_fields}
        self.descriptions = {caption_text(field) for field in description_fields}
        self.leaves = defaultdict(set)
        self.assortments = defaultdict(set)
        self.parent_captions = {path: {caption_text(value) for value in captions.values()}
                                for path, captions in catalog.nodes.items() if path.count('/') == 2}
        for leaf in catalog.leaves:
            parent = leaf.rsplit('/', 1)[0]
            for language in catalog.nodes[leaf]:
                captions = catalog.labels(leaf, language)
                self.leaves[caption_text(captions[-1])].add(leaf)
                self.assortments[caption_text(' / '.join(captions[:3]))].add(parent)

    def match(self, evidence):
        titles, explicit, assortments = set(), set(), set()
        for part in evidence.split(' | '):
            field, separator, value = part.partition(': ')
            field = caption_text(field)
            if not separator or not value:
                continue
            if field in self.titles:
                titles.add(caption_text(value))
                continue
            if field in self.descriptions:
                field, separator, value = value.partition(': ')
                field = caption_text(field)
                if not separator:
                    continue
            if field in ORDER_FIELDS:
                explicit.add(caption_text(value))
            elif field in ASSORTMENT_FIELDS:
                assortments.add(caption_text(value))
        if len(assortments) != 1 or len(explicit or titles) != 1 or len(titles) > 1:
            return None
        parents = self.assortments.get(next(iter(assortments)), ())
        names = self.leaves.get(next(iter(explicit or titles)), ())
        possible = {leaf for leaf in names if leaf.rsplit('/', 1)[0] in parents}
        if len(possible) != 1:
            return None
        selected = next(iter(possible))
        if explicit and titles:
            title = next(iter(titles))
            matching_title = self.leaves.get(title, ())
            parent = selected.rsplit('/', 1)[0]
            if matching_title and selected not in matching_title and title not in self.parent_captions[parent]:
                return None
        return selected


def record(counter, examples, expected, menu, anchor):
    counter['records'] += 1
    counter['eligible'] += expected is not None
    counter['baseline_exact_first'] += bool(expected and menu and menu[0] == expected)
    counter['baseline_exact_offered'] += bool(expected and expected in menu)
    counter['anchor_applied'] += bool(anchor)
    counter['anchor_exact'] += bool(expected and anchor == expected)
    counter['anchor_conflict'] += bool(anchor and anchor != expected)
    if anchor and anchor != expected and len(examples) < 12:
        examples.append({'expected': expected, 'anchor': anchor, 'baseline': menu})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=35)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS
    from runtime.retrieval import evidence_terms

    catalog = Catalog(CATALOG)
    changes = progress['catalog_refresh'].get('comparison', {})
    removed = set(changes.get('removed_paths', ())) | set(changes.get('changed_descriptions', ()))
    valid = set(catalog.leaves) - removed
    fit = read_json(verify_checkpoint(config['checkpoint']) / 'training.json')['events']
    exposed = {row['expected'] for row in fit if row.get('expected') and row.get('answer') != 'X'}
    protected = set(read_json(ROOT / config['guard'])['family_ids'])
    index = WeightedIndex(catalog, terms)
    anchor = CatalogAnchor(catalog, TITLE_FIELDS, DESCRIPTION_FIELDS)
    counts, per_leaf = defaultdict(Counter), defaultdict(Counter)
    examples = defaultdict(list)
    present_ids, excluded = set(), set()
    latest = started

    def results():
        nonlocal latest
        for row in normalized_rows(config['panel']):
            if monotonic() >= stop:
                raise TimeoutError('Full catalog coverage trial reached its experimental bound')
            if row['id'] in present_ids:
                raise ValueError('A catalog fixture was repeated')
            present_ids.add(row['id'])
            leaf = row['expected']
            if leaf in removed:
                excluded.add(leaf)
                continue
            if not leaf or leaf not in valid or row['group'] != leaf.rsplit('/', 1)[0]:
                raise ValueError('A catalog coverage fixture does not match its registered family')
            evidence = row['evidence']
            _, base = index.retrieve(evidence_terms(evidence), row['language'])
            weighted = index.weighted(query_weights(evidence, terms), row['language'])
            original = merge_menu(base[:4], weighted, base)
            selected = anchor.match(evidence)
            if selected not in valid:
                selected = None
            candidate = merge_menu([selected] if selected else [], original)
            for key in ('all', f"format::{row['format']}", f"language::{row['fixture_language']}",
                        f"basis::{row.get('scope_evidence', 'unknown')}",
                        'protected family' if row['group'] in protected else 'other family',
                        'fitted leaf' if leaf in exposed else 'unfitted leaf'):
                c = counts[key]
                record(c, examples['anchor_conflicts'] if key == 'all' else [], leaf, original, selected)
                c['candidate_exact_offered'] += leaf in candidate
                c['candidate_exact_first'] += candidate[0] == leaf if candidate else False
            for name, success in (('baseline_offered', leaf in original), ('baseline_first', bool(original and original[0] == leaf)),
                                  ('anchor_exact', selected == leaf), ('candidate_offered', leaf in candidate),
                                  ('candidate_first', bool(candidate and candidate[0] == leaf))):
                per_leaf[leaf][name] += success
            per_leaf[leaf]['probes'] += 1
            if leaf not in original and len(examples['baseline_omissions']) < 16:
                examples['baseline_omissions'].append({'id': row['id'], 'expected': leaf, 'anchor': selected,
                                                       'baseline': original, 'evidence': evidence})
            if monotonic() - latest >= 30:
                latest = monotonic()
                update_current(phase=f"Measured {len(present_ids):,} registered catalog probes",
                               hill_metrics={'paired catalog probes': len(present_ids), 'leaves seen': len(per_leaf)}, device='cpu')
            yield {'id': row['id'], 'expected': leaf, 'group': row['group'], 'anchor': selected,
                   'menus': {'weighted_eight': original, 'path_anchor_eight': candidate}}

    path = FOLDER / f"{config['id']}-menus.jsonl.gz"
    trace = persist(path, results())
    if len(present_ids) != config['panel']['records'] or per_leaf.keys() != valid:
        raise ValueError('The ordered coverage suite did not represent every comparable leaf')
    coverage = defaultdict(Counter)
    for leaf, outcomes in per_leaf.items():
        for bucket in ('all', 'fitted leaf' if leaf in exposed else 'unfitted leaf'):
            coverage[bucket]['leaves'] += 1
            for metric, hits in outcomes.items():
                if metric != 'probes':
                    coverage[bucket][f'{metric}_any'] += hits > 0
                    coverage[bucket][f'{metric}_all'] += hits == outcomes['probes']
    output = FOLDER / f"{config['id']}.json"
    report = {'records': len(present_ids), 'paired': trace['records'], 'current_catalog': progress['catalog_refresh']['version'],
              'pin': catalog.version, 'excluded_changed_leaves': sorted(excluded), 'model_scope': 'candidate generation only',
              'stats': counts, 'leaf_coverage': coverage, 'examples': examples, 'trace': trace,
              'seconds': monotonic() - started}
    write_json(output, report)
    update_current(phase=f"Verified candidate coverage across {len(valid):,} shared catalog leaves",
                   hill_metrics=dict(coverage['all']),
                   provenance={'path': output.relative_to(ROOT).as_posix(), 'sha256': digest(output)}, device='cpu')


if __name__ == '__main__':
    main()
