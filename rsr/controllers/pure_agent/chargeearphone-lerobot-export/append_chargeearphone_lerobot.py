"""Pack the November 17 ChargeEarphone additions and apply the H20 y04 review."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil

import export_chargeearphone_lerobot as exporter
from sdk_alignment import SDKAlignment

H20 = Path('/opt/zetta-rsr/code/rax')
H100 = Path('/opt/external/pen-explore-runtime/opt/zetta-rsr/code/rax')
COHORT = {
    'h20': ('earphone-v02-h20', 'earphone-y01-h20', 'earphone-y02-h20', 'earphone-y04-h20'),
    'h100': ('earphone-v02', 'earphone-y01', 'earphone-y02'),
}
Y04 = 'earphone-y04-h20'
PASSED = set('006-02 006-01 012-03 021-01 021-03 022-03 028-01 028-02 028-03 029-02 029-03 031-01 036-03 038-02 040-02 042-02 046-01'.split())
REJECTED = {'001-01', '010-03'}
PRIOR = 'artifacts/lerobot/ChargeEarphone-RAX-Rollouts'
ATTEMPT = re.compile(r'\d{3}-\d{2}')
STAMP = '20261117'


def batch(root, name):
    return root / 'artifacts' / f'chargeearphone-collection-{name}'


def results(directory):
    return {p.parent.name: exporter.read(p) for p in sorted(directory.glob('*/result.json'))
            if ATTEMPT.fullmatch(p.parent.name)}


def review():
    folder = batch(H20, Y04)
    rows = results(folder)
    if len(rows) != 129 or not (PASSED | REJECTED) <= rows.keys():
        raise ValueError('y04 attempt inventory changed')
    for key, decision in sorted({**dict.fromkeys(PASSED, True), **dict.fromkeys(REJECTED, False)}.items()):
        row = rows[key]
        if (row.get('adjudication') or {}).get('source') == 'user_review':
            if row['success'] != decision:
                raise ValueError(f'Conflicting review on {key}')
            continue
        row['adjudication'] = dict(source='user_review', decision='success' if decision else 'failure',
                                   reviewed_at=datetime.now(timezone.utc).isoformat(),
                                   automated_outcome=row['outcome'], automated_success=row['success'])
        row.update(success=decision, outcome='success' if decision else 'user_review_failed')
        exporter.save(folder / key / 'result.json', row)
    if sum(item['success'] is True for item in rows.values()) != 34:
        raise ValueError('Unexpected reviewed success total')
    summary = exporter.read(folder / 'summary.json')
    summary.update(successes=34, results=list(rows.values()))
    exporter.save(folder / 'summary.json', summary)
    print('y04 labels updated: 17 promoted, 2 rejected, 17 existing passes retained')


def pack(host, prior, output, workers):
    root = H20 if host == 'h20' else H100
    seen = {x['instance_id'] for x in exporter.read(prior)['episodes']}
    rows = []
    for name in COHORT[host]:
        folder = batch(root, name)
        for key, record in results(folder).items():
            if record['success'] is not True or record['instance_id'] in seen:
                continue
            source = re.search(r'\d{3}$', record['source']).group()
            run = root / 'runtime' / Path(record['root']).name
            trial = exporter.read(run / 'trial-result.json')
            if trial['instance_id'] != record['instance_id']:
                raise ValueError(f'Runtime does not match {name}/{key}')
            seen.add(record['instance_id'])
            rows.append(dict(id=f'{host}--{name}--{key}', host=host, scene=source, root=str(run),
                             controller_sha256=record['controller_sha256'],
                             accepted_by=(record.get('adjudication') or {}).get('source', 'rollout_evaluator'),
                             result_path=str(folder / key / 'result.json')))
    expected = {'h20': 123, 'h100': 60}[host]
    if len(rows) != expected:
        raise ValueError(f'{host}: expected {expected}, found {len(rows)}')
    output.mkdir()
    exporter.save(output / 'snapshot.json', {'sources': rows})
    sdk = SDKAlignment(exporter.BASE / 'sdk-profile.json')
    contract = exporter.read(exporter.BASE / 'reference-signals.json')
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(exporter.pack_one, row, output, sdk, contract): row for row in rows}
        records = []
        for future, row in futures.items():
            try:
                record = future.result()
            except Exception as exc:
                raise RuntimeError(f'Could not pack {row["id"]}') from exc
            records.append(record['id'])
            print(host, len(records), '/', expected, record['id'], flush=True)
    exporter.save(output / 'packed.json', {'records': records})


def prune(dataset):
    ready = exporter.read(dataset / 'READY.json')
    if ready['status'] != 'validated' or ready['episodes'] != 354:
        raise ValueError('Updated LeRobot dataset has not passed validation')
    manifest = exporter.read(dataset / 'provenance/source_inventory.json')['episodes']
    converted = {row['instance_id'] for row in manifest}
    if len(converted) != 354:
        raise ValueError('Export has duplicate or missing instance IDs')
    folder = batch(H20, Y04).resolve()
    rows = results(folder)
    good = {key: row for key, row in rows.items() if row['success'] is True}
    bad = {key: row for key, row in rows.items() if row['success'] is False}
    if len(good) != 34 or len(bad) != 95 or not PASSED <= good.keys() or not REJECTED <= bad.keys():
        raise ValueError('Unexpected y04 prune scope')
    if not {r['instance_id'] for r in good.values()} <= converted or {r['instance_id'] for r in bad.values()} & converted:
        raise ValueError('LeRobot membership does not match reviewed successes')
    runtime = (H20 / 'runtime').resolve()
    targets = {}
    from services.arx.host import state
    for key, row in bad.items():
        attempt = folder / key
        run = Path(row['root'])
        if (run != runtime / f'ce6952cf-{key}' or run.resolve() != run
                or attempt.resolve() != attempt or attempt.parent != folder):
            raise ValueError(f'Unexpected deletion path for {key}')
        info = state(run)
        if info['alive'] or info['instance_id'] != row['instance_id']:
            raise ValueError(f'Runtime is active or does not match {key}')
        if not (attempt.is_dir() and run.is_dir()):
            raise ValueError(f'Missing deletion target for {key}')
        targets[key] = (attempt, run)
    audit = folder / f'prune-audit-{STAMP}.json'
    exporter.save(audit, {'dataset': str(dataset), 'retained_successes': sorted(good),
                         'purge_plan': {key: [str(p) for p in paths] for key, paths in targets.items()},
                         'rejected_results': bad})
    for attempt, run in targets.values():
        shutil.rmtree(run)
        shutil.rmtree(attempt)
    if set(results(folder)) != set(good) or any(p.exists() for paths in targets.values() for p in paths):
        raise ValueError('Could not verify y04 purge')
    summary = exporter.read(folder / 'summary.json')
    summary.update(attempts=len(good), successes=len(good), generated_attempts=len(rows), removed_attempts=len(bad),
                   results=list(good.values()), prune_audit=audit.name)
    exporter.save(folder / 'summary.json', summary)
    print(f'y04: kept {len(good)} successful attempts and removed {len(bad)} unsuccessful attempts with their runtimes')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    sub.add_parser('review')
    a = sub.add_parser('pack')
    a.add_argument('--host', choices=tuple(COHORT), required=True)
    a.add_argument('--prior', type=Path, required=True)
    a.add_argument('--output', type=Path, required=True)
    a.add_argument('--workers', type=int, default=6)
    a = sub.add_parser('prune')
    a.add_argument('--dataset', type=Path, required=True)
    args = parser.parse_args()
    if args.mode == 'pack':
        pack(args.host, args.prior, args.output, args.workers)
    elif args.mode == 'review':
        review()
    else:
        prune(args.dataset)
