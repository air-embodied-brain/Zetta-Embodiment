"""Select posterior-mean pregrasps and run one staged rollout per scene variant.

Selection uses the original rollout's first measured reset geometry. IK uses
live stabilized geometry, preserving the selected gripper/target relation.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import threading
import time

from scripts.characterization.pickup import journal_frames
from scripts.characterization.randomize_target import (
    STOP, read, source_sample, target_parameterization, write,
)
from scripts.characterization.run_variant_pose_matrix import run_with_resume_retries
from scripts.characterization.staging import StagingIndex


def select_variants(root, variants, records, target, *, distance_threshold=.04,
                    bandwidth=.03, kernel_cutoff=.05, score_workers=4):
    """Freeze selections against one historical dataset; never learn from this run."""
    load_started = time.perf_counter()
    index = StagingIndex(records)
    index_build_seconds = time.perf_counter() - load_started
    parents, selections = {}, {}
    target_id = target['target_object_id']
    for variant in variants:
        frames = journal_frames(variant / 'rollout001/private/gateway/journal.sqlite3')
        first = min(frames, key=lambda frame: frame['step_index'])
        geometry = first['geometry']
        selection_started = time.perf_counter()
        result = index.stage(
            geometry['task_objects'][target_id],
            ideal_target_local_pose=target['target_local_pose'],
            lift_joint_pose=geometry['lift_joint_pose'],
            near_criterion={'distance_threshold': distance_threshold},
            cutoff=kernel_cutoff,
            score_method='posterior_mean', success_threshold=None,
            allow_restaging=False, bandwidth=bandwidth, workers=score_workers)
        selection_seconds = time.perf_counter() - selection_started
        if result['status'] != 'staging':
            raise ValueError(f'{variant.name}: no evidence inside the requested neighborhood; '
                             'robot restaging is disabled')
        parent = result['record']
        # The winning observation supplies the arm IK seed, never base/lift state.
        source_geometry, state = source_sample(root, parent)
        source_geometry = dict(source_geometry, target_object_id=target_id,
                               target_object_pose=source_geometry['task_objects'][target_id])
        object_id, _, interface = target_parameterization(variant, source_geometry)
        parents[variant.name] = parent, source_geometry, state, object_id, interface
        selections[variant.name] = dict(
            reset_frame_index=first['step_index'], selection=result,
            candidate_selection_seconds=selection_seconds, index_build_seconds=index_build_seconds,
            score_method='posterior_mean', success_threshold=None,
            allow_restaging=False, bandwidth_m=bandwidth,
            target2robot_criterion={'distance_threshold': distance_threshold},
            combined_kernel_cutoff_m=kernel_cutoff)
        print(f'{variant.name}: score={result["score"]:.6f}, '
              f'effective_samples={result["effective_samples"]:.2f}, '
              f'winner={parent["episode_id"]}:{parent["frame_index"]}', flush=True)
    return parents, selections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--source-records', type=Path, required=True)
    parser.add_argument('--target', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--records', type=Path, required=True)
    parser.add_argument('--variants', nargs='+', help='variant names to run, e.g. variant_0020')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--gpus', default='0,1,2,3')
    parser.add_argument('--score-workers', type=int, default=4)
    parser.add_argument('--distance-threshold', type=float, default=.04)
    parser.add_argument('--bandwidth', type=float, default=.03)
    parser.add_argument('--kernel-cutoff', type=float, default=.05,
                        help='combined target2robot/gripper2target distance cutoff in metres')
    parser.add_argument('--isaac-python', required=True)
    parser.add_argument('--policy-python', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--render-side-front', choices=('none', 'left', 'right'), default='right')
    parser.add_argument('--max-resume-retries', type=int, default=3)
    parser.add_argument('--dry-run', action='store_true', help='select all winners, without starting simulation')
    args = parser.parse_args()
    args.root = args.root.resolve(strict=True)
    args.target = args.target.resolve(strict=True)
    source = args.source_records.resolve(strict=True)
    destination = args.records.resolve()
    output = args.output_root.resolve()
    if source == destination:
        parser.error('input and output JSONL paths must differ')
    gpus = [gpu.strip() for gpu in args.gpus.split(',')]
    if args.workers < 1 or len(gpus) != args.workers or not all(gpus):
        parser.error('provide one GPU entry per worker (sharing GPUs is allowed)')
    if args.max_resume_retries < 0:
        parser.error('--max-resume-retries must be nonnegative')
    variants = sorted(path for path in args.root.glob('variant_[0-9][0-9][0-9][0-9]')
                      if (path / 'trial.json').is_file())
    if len(variants) != 36:
        parser.error(f'expected 36 variants, found {len(variants)}')
    if args.variants:
        requested = set(args.variants)
        variants = [variant for variant in variants if variant.name in requested]
        if len(variants) != len(requested):
            parser.error('unknown variant name')
    source_bytes = source.read_bytes()
    records = [json.loads(line) for line in source_bytes.splitlines() if line.strip()]
    parents, selections = select_variants(
        args.root, variants, records, read(args.target),
        distance_threshold=args.distance_threshold, bandwidth=args.bandwidth,
        kernel_cutoff=args.kernel_cutoff,
        score_workers=args.score_workers)
    if args.dry_run:
        print(f'{len(variants)} winners selected; no simulations launched.')
        return
    if destination.exists() and not args.resume:
        parser.error('output records already exist; use --resume')
    output.mkdir(parents=True, exist_ok=args.resume)
    destination.parent.mkdir(parents=True, exist_ok=True)
    directory_fd = os.open(output, os.O_RDONLY)
    try:
        try:
            fcntl.flock(directory_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f'another runner owns {output}')
        manifest = dict(source_records=str(source),
                        source_sha256=hashlib.sha256(source_bytes).hexdigest(),
                        target=read(args.target), selections=selections,
                        checkpoint=str(Path(args.checkpoint).resolve()),
                        records_path=str(destination))
        manifest_path = output / 'staging_selections.json'
        if manifest_path.exists():
            previous_manifest = read(manifest_path)
            def without_timing(value):
                result = json.loads(json.dumps(value))
                for selection in result['selections'].values():
                    selection.pop('candidate_selection_seconds', None)
                    selection.pop('index_build_seconds', None)
                return result
            if without_timing(previous_manifest) != without_timing(manifest):
                parser.error('resume inputs or selections changed; choose a new output directory')
        else:
            write(manifest_path, manifest)
        args.staging_parents = parents
        STOP.clear()
        interrupted = threading.Event()
        def cancel(*_):
            interrupted.set()
            STOP.set()
        previous = {sig: signal.signal(sig, cancel) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            run_with_resume_retries(args, variants, records, output, destination, interrupted)
            if interrupted.is_set():
                raise SystemExit(130)
            timing = {}
            for variant in variants:
                selection = read(manifest_path)['selections'][variant.name]
                report = read(output / variant.name / variant.name / 'gripper_target_ik.json')
                timing[variant.name] = dict(
                    candidate_selection_seconds=selection['candidate_selection_seconds'],
                    index_build_seconds=selection['index_build_seconds'],
                    winning_score=selection['selection']['score'],
                    ik_solving_seconds=report.get('ik_solving_seconds'),
                    initialized_staging_seconds=report.get('initialized_staging_seconds'))
            write(output / 'staging_metrics.json', timing)
        except Exception:
            if interrupted.is_set():
                raise SystemExit(130)
            raise
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
    finally:
        os.close(directory_fd)


if __name__ == '__main__':
    main()
