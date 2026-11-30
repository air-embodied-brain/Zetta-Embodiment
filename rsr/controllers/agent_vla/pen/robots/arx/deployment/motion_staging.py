"""Live reset -> pure selection -> gateway IK motion -> fresh VLA continuation."""
import json
from pathlib import Path
import sqlite3
import time

import numpy as np

from robots.arx.deployment.runner import RolloutRunner
from robots.arx.initialized_staging import residual
from scripts.characterization.randomize_target import source_sample
from scripts.characterization.staging import StagingIndex, _pose, _transform


class MotionStagingRunner(RolloutRunner):
    def save_metrics(self, metrics):
        # Progress is mutable; RolloutRunner._save deliberately seals artifacts.
        path = self.output / 'motion_staging.json'
        temporary = path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(metrics, allow_nan=False, indent=2) + '\n')
        temporary.replace(path)

    def __init__(self, trial, output, config):
        super().__init__(trial, output)
        self.staging_config = config

    def geometry(self):
        journal = self.output / 'private/gateway/journal.sqlite3'
        connection = sqlite3.connect(f'file:{journal.resolve()}?mode=ro', uri=True)
        try:
            encoded = connection.execute("SELECT payload FROM records WHERE kind='rollout_geometry' ORDER BY sequence DESC LIMIT 1").fetchone()
            geometry = json.loads(encoded[0])
        finally:
            connection.close()
        if geometry['step_index'] != self.snapshot['observation']['step_index']:
            raise ValueError('staging geometry and current observation do not match')
        return geometry['geometry']

    def loop(self):
        config = self.staging_config
        target = json.loads(Path(config['target']).read_text())
        records = [json.loads(line) for line in Path(config['records']).read_text().splitlines() if line.strip()]
        geometry = self.geometry()
        lift = _transform(geometry['lift_joint_pose'])
        target_id = target['target_object_id']
        local = _transform(target['target_local_pose'])
        index_started = time.perf_counter()
        index = StagingIndex(records)
        index_seconds = time.perf_counter() - index_started
        started = time.perf_counter()
        selection = index.stage(geometry['task_objects'][target_id],
            ideal_target_local_pose=target['target_local_pose'],
            lift_joint_pose=geometry['lift_joint_pose'],
            near_criterion={'distance_threshold': config.get('distance_threshold', .04)},
            cutoff=config.get('kernel_cutoff', .05),
            bandwidth=config.get('bandwidth', .03),
            score_method='posterior_mean', success_threshold=None, allow_restaging=False)
        selection_seconds = time.perf_counter() - started
        if selection['status'] != 'staging':
            raise ValueError('no staging candidate; robot restaging is disabled')
        _, source_state = source_sample(Path(config['source_root']), selection['record'])
        relative = _transform(selection['record']['gripper_pose_in_target'])
        metrics = dict(selection=selection, candidate_selection_seconds=selection_seconds,
                       index_build_seconds=index_seconds, motion_history=[],
                       staging_speed_scale=config.get('staging_speed_scale', 5.0),
                       original_reset_geometry=geometry, status='moving')
        self.save_metrics(metrics)
        motion_started = time.perf_counter()
        for attempt in range(config.get('max_staging_calls', 32) + 1):
            self.collect()
            geometry = self.geometry()
            lift_shift, lift_rotation = residual(_transform(geometry['lift_joint_pose']), lift)
            if lift_shift > .001 or lift_rotation > .003:
                raise ValueError('fixed lift frame moved during staging')
            desired = _transform(geometry['task_objects'][target_id]) @ local @ relative
            error, angle = residual(_transform(geometry['gripper_pose']), desired)
            metrics['motion_history'].append(dict(attempt=attempt, position_error_m=error,
                rotation_error_rad=angle, step_index=self.snapshot['observation']['step_index']))
            self.save_metrics(metrics)
            if error <= config.get('position_tolerance_m', .002) and angle <= config.get('rotation_tolerance_rad', .01):
                break
            if attempt == config.get('max_staging_calls', 32):
                raise ValueError(f'staging did not converge: {error:g} m, {angle:g} rad')
            result = self.dispatch('arx.move_gripper_pose', dict(
                gripper_pose_world=_pose(desired), ik_seed=source_state[7:13], settling_steps=0,
                max_joint_step_rad=.015 * config.get('staging_speed_scale', 5.0)),
                'runner', {'rationale': 'Stage to the selected object-relative pregrasp before VLA'})
            if result['status'] != 'completed':
                raise ValueError(f'staging tool failed: {result}')
        metrics.update(status='verified', motion_seconds=time.perf_counter() - motion_started,
                       vla_start_step=self.snapshot['observation']['step_index'])
        journal = self.output / 'private/gateway/journal.sqlite3'
        with sqlite3.connect(str(journal)) as connection:
            plans = [json.loads(row[0]) for row in connection.execute(
                "SELECT payload FROM records WHERE kind='native_staging_plan'")]
        metrics['ik_solving_seconds'] = sum(plan['ik_solving_seconds'] for plan in plans)
        metrics['plans'] = plans
        self.save_metrics(metrics)
        self.nominal_stop_step = metrics['vla_start_step'] + config['nominal_steps']
        return super().loop()
