# Episode library contract

The one-call endpoint accepts `dataset`, optional shared `environment_parameters`, optional episode IDs, and a refinement request. A dataset-side `refinement.json` registers the prepared inputs once:

```json
{
  "schema_version": 1,
  "backend": "pickup_locked",
  "seed_bundle": "../../inputs/seed_scene",
  "observations": "../../inputs/observations",
  "world_observations": "../../inputs/world_observations",
  "episode_ids": [0, 1, 2],
  "export_episode_ids": [0, 1, 2],
  "camera_proposals": false,
  "instruction": "Refine shared nonrobot assets from the interaction history."
}
```

Paths are relative to the dataset or absolute within the checkout. A missing calibration/seed is rejected explicitly; the service does not guess metric geometry or substitute canned scenes for unseen tasks.

The seed contains `scene/scene.xml`, referenced assets, `runtime_config.json`, controller helpers, `episodes/episode_NNNNNN.npz` reset states and `reference/episode_NNNNNN.npz` action arrays. Shared properties are kept in one scene. Episode-specific poses are separate arrays. The included modeling CLI can produce initial assets; other reconstruction tools can supply the same portable seed contract.

The real observation store contains three views per episode: packed semantic masks with validity arrays and RGB arrays at the exact source timestamps. Missing evidence is excluded explicitly. Optional world observations include coordinate convention, uncertainty, validity, calibration provenance and checksums.

`environment_parameters` are bounded initial priors recorded separately from learned promotions. Reusing the same library/cohort/prior contract resumes its project history; different priors create a separate project unless an explicit name conflicts, in which case HTTP 409 is returned.

The HTTP scene inventory returns geometry, visual materials, physical parameters, light sources and camera definitions for every link. Complete nonrobot asset edits can be submitted through the proposal interface under the project's `artifacts` directory. They cannot change robot bodies, reset trajectories or executable controller helpers.
