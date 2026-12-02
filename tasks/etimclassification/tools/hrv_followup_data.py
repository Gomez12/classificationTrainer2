"""Build version-matched heat-recovery classification groups from documented source lines."""

import argparse
import re
from collections import Counter
from random import Random

from runtime.class_verification import verify_prompt
from runtime.hrv import application_prompt
from tools.ordered_epbd_cases import labelled, load_ventilation, pairs
from tools.prepare_cases import ARTIFACTS, decision, write_rows
from tools.retrieval_session import checked_rows, checksum, read_json, save_json

CODES = ('EC011285', 'EC011286')
CONTEXTS = {
    'nl': (('voor een eengezinswoning', 'voor afzonderlijke appartementen',
            'centraal systeem voor de woning', 'gebalanceerde ventilatie van een woonhuis'),
           ('voor meerdere klaslokalen', 'voor een kantoorgebouw', 'voor een openbare bibliotheek',
            'voor een winkelpand', 'voor vergaderruimtes', 'voor een sporthal')),
    'fr': (('pour maison individuelle', 'pour appartements séparés',
            'système central pour logement', 'ventilation équilibrée de la maison'),
           ('pour plusieurs salles de classe', 'pour un immeuble de bureaux', 'pour une bibliothèque publique',
            'pour un magasin', 'pour salles de réunion', 'pour un gymnase')),
}
PREFIXES = {'nl': ('Ventilatiegroep met 2 luchtstromen en met warmteterugwinning',
                   'Complete dubbelstroom-unit met warmteterugwinning'),
            'fr': ("Groupe de ventilation à deux flux avec récupération de chaleur",
                   "Unité complète de ventilation double flux avec récupération thermique")}


def deduplicate_models(families):
    for split in families.values():
        for family, groups in split.items():
            if family not in {'dantherm-hch', 'swegon-global-lp'}:
                continue
            unique = {}
            for group, row in groups.items():
                title = row['evidence']['nl'].split(' | ', 2)[1]
                if family == 'swegon-global-lp':
                    title = title.removesuffix(' R')
                name = re.sub(r'[^a-z0-9]', '', title.casefold())
                unique.setdefault(name, (group, row))
            split[family] = dict(unique.values())


def cohort_members(rows):
    return {(row['group_id'], row['locale'], row['class_id']) for row in rows}


def proposals(rows, catalogs, prompt_function):
    for row in rows:
        for code in CODES:
            if code not in catalogs[row['version']]['Class']:
                raise ValueError('Ventilation proposal absent in the target release')
            target = 'fits' if code == row['class_id'] else 'does not fit'
            prompt = prompt_function(catalogs[row['version']], row['version'], row['evidence'], code, row['locale'])
            yield decision(row, prompt, target, ['fits', 'does not fit'], 'class', target, proposed_class=code)


def synthetic(catalogs, rng, count=96):
    for index in range(count):
        category = index % 2
        code = CODES[category]
        release = rng.choice(sorted(catalogs))
        flow = rng.choice((220, 280, 350, 430, 550, 650))
        ident = f'hrv-synthetic-{index:03}'
        for locale, contexts in CONTEXTS.items():
            yield {'id': ident + ':' + locale, 'group_id': ident, 'class_id': code,
                   'version': release, 'locale': locale, 'source': 'HRV contextual synthetic',
                   'catalog_group': catalogs[release]['Class'][code]['group'], 'split': 'train',
                   'evidence': f'{rng.choice(PREFIXES[locale])} | {rng.choice(contexts[category])} | {flow} m³/h'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    cfg = read_json(parser.parse_args().config)
    catalogs = read_json(ARTIFACTS / 'catalogs.json')
    rows = [row for row in checked_rows(cfg['source']) if row['source'].endswith('!4-4')]
    families = labelled(rows, load_ventilation(cfg['evidence']), catalogs, cfg['seed'])
    if cfg.get('deduplicate_models'):
        deduplicate_models(families)
    old_held = [row for spec in cfg['previous_held'] for row in checked_rows(spec)]
    protected = {row['group_id'] for row in old_held}
    products = {split: list(pairs(split, families[split], 12, cfg['seed']))
                for split in ('train', 'development', 'confirmation')}
    if fixed := cfg.get('fixed_development'):
        original = checked_rows(fixed)
        if cohort_members(original) != cohort_members(products['development']):
            raise ValueError('The approved development membership changed')
        products['development'] = original
    if protected & {row['group_id'] for row in products['train']}:
        raise ValueError('Previously held products entered training')
    groups = [{row['group_id'] for row in rows} for rows in products.values()]
    if sum(map(len, groups)) != len(set.union(*groups)):
        raise ValueError('Related products cross current splits')
    if cfg.get('confirmation_only'):
        if products['train'] or products['development'] or protected & groups[-1]:
            raise ValueError('The supplemental confirmation must contain only new held products')
        outputs = {'confirmation': products['confirmation']}
    else:
        native_training = products['train']
        if cfg.get('native_sampling'):
            native_training = [{**row, 'source': 'EPBD native ' + row['class_id']}
                               for row in native_training]
        prompt = {'catalog': verify_prompt, 'application': application_prompt}[cfg.get('prompt', 'catalog')]
        contextual = synthetic(catalogs, Random(cfg['seed']), cfg.get('synthetic_groups', 96))
        outputs = {**products, 'training-proposals': list(proposals(
            [*native_training, *contextual], catalogs, prompt)),
            'development-proposals': list(proposals(products['development'], catalogs, prompt))}
    report = {}
    for split, rows in outputs.items():
        if split.endswith('-proposals'):
            rows = [{**row, 'group_id': f"{row['group_id']}:{row['locale']}"} for row in rows]
        name = f"{cfg['id']}-{split}.jsonl"
        write_rows(name, rows)
        report[split] = {'path': name, 'sha256': checksum(ARTIFACTS / name), 'rows': len(rows),
                         'groups': len({r['group_id'] for r in rows}),
                         'by_class': Counter(r['class_id'] for r in rows),
                         'families': sorted({r['parent_group'] for r in rows if 'parent_group' in r})}
    save_json(ARTIFACTS / (cfg['id'] + '.json'), report)
    print(report, flush=True)


if __name__ == '__main__':
    main()
