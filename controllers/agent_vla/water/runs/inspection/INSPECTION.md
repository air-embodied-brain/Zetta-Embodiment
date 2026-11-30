# PourWater v3 Inspection

Ten fresh pure-VLA episodes ran on the RTX 5090 host. Inspection ended after reviewing these rollouts and replaying the proposed rules on committed prefixes. The journal operations show zero adjustments, rollbacks, takeovers, agent calls, or recoveries. No exploration round ran. [Operation audit](evidence/baseline_operations.json)

The evaluator requires a 5 cm kettle lift, at least 40% water capture in the upright cup while cumulative spill is below 5%, and a 5 cm cup lift. The progress score is the fraction of those three milestones credited at the final committed observation. The capture milestone can latch when first passed, but a spill of 5% or more clears it. Kettle release was inspected independently. [Scene stage graph](../../docs/agent/POURWATER_STAGE_GRAPH.md)

## Results

Five episodes passed. All ten lifted and put down the kettle, and all ten reached 40% capture at pour exit. Five had already exceeded the spill limit by then. Two episodes never lifted the red cup 5 cm. Three reached 5 cm and subsequently tipped or lost the cup while the left gripper was still near closure, adding spill. Success ends the rollout on the 5 cm milestone, so the successfully scored cases offer no matched later retention observation.

| Episode | Pour exit capture | Pour exit spill | Final capture | Final spill | Final score |
| --- | ---: | ---: | ---: | ---: | ---: |
| [004](pourwater--episode004/result.json) | 44.67% | 0.22% | 44.70% | 0.72% | 1.000 |
| [005](pourwater--episode005/result.json) | 49.62% | 11.88% | 49.62% | 11.98% | 0.333 |
| [007](pourwater--episode007/result.json) | 46.95% | 2.63% | 47.01% | 2.68% | 1.000 |
| [012](pourwater--episode012/result.json) | 56.75% | 8.53% | 3.02% | 61.56% | 0.667 |
| [032](pourwater--episode032/result.json) | 62.98% | 8.36% | 8.63% | 62.89% | 0.667 |
| [058](pourwater--episode058/result.json) | 60.02% | 3.70% | 60.11% | 3.99% | 1.000 |
| [082](pourwater--episode082/result.json) | 53.18% | 15.51% | 12.35% | 55.23% | 0.667 |
| [108](pourwater--episode108/result.json) | 70.79% | 1.72% | 70.84% | 1.74% | 1.000 |
| [136](pourwater--episode136/result.json) | 63.13% | 8.55% | 63.13% | 8.57% | 0.333 |
| [160](pourwater--episode160/result.json) | 71.88% | 1.71% | 71.88% | 1.76% | 1.000 |

## Evidence and proposed rules

- The stage table records the pre-stage observation, measured onset marker, physical outcome, and final result for every episode. Each observation links to its synchronized three-camera and external video frames. Frame zero is reset. Both videos have one frame for every committed observation at 20 Hz. The traces keep raw requests, applied commands, measured joint states, and both measured gripper and wrist poses distinct. The contact sheets sample the corresponding front, right wrist, left wrist and external views. [Stage outcomes](STAGE_OUTCOMES.md), [verification and final scores](evidence/scores.json), [candidate reference poses](evidence/favorable_poses.json)
- At the dry pour approach, a 26.5 mm radial outlet-offset threshold flagged 005, 012, 032 and 082. It missed 136, whose outlet moved from 22.0 mm in the check window to 37.9 mm at peak tilt. The five passing pours all fell below the proposed entry threshold. Some passing pours still moved farther out during flow, so outlet offset alone does not establish stream landing or cause. The 10 mm motion cap makes 032 and 082 limited probes of the suspected correction. [Prefix replay](evidence/rule_replay.json)
- Cup rollback detected a supported missed-lift exit in 005, 082 and 136. All three were already over the spill threshold. Consequently the replay returned zero eligible rollbacks and ten continues. The stock motion interface would also need left-arm control and a verified return path for this proposal. Review of the kettle-to-gripper transform shows a possible upstream influence on outlet location, with insufficient evidence to assign it as the cause. [Hypotheses](knowledge/inspection/hypotheses.yaml), [rules](knowledge/inspection/rules.yaml)

## Run provenance

The run used ten sealed scenes from the prepared water_finger20n_v1 batch and the sibling step-900 multitask bundle. The launcher kept the preparation's reset and inference seeds. Scene SHA-256 checks passed. Checkpoint metadata, model normalization statistics and tokenizer hashes match the policy contracts. The Landlock launcher granted read-only access to those prepared inputs and dependencies and denied access to prior-run outputs and canonical project code at runtime. Canonical v3 skill and agent documentation copies passed their SHA-256 checks. [Input manifest](manifest.json), [confinement check](evidence/confinement_check.txt), [skill and documentation hashes](skill-and-docs.sha256)

The initial package omitted the gateway entry module. Episodes 004, 005 and 007 stopped at startup with zero physical steps. Their invalid receipts remain under failed_setup. A retry then hit an unsupported JAX persistent cache path before execution. The final retries used normal policy compilation with a dedicated server on GPU 2, fresh gateways, and the original scene and inference seeds. The successful evidence set includes one completed baseline per scene. The launcher stopped its own policy servers, and the final compute-process query was empty. [Initial launch log](launch.log), [retry launch log](launch_retry.log), [retry input manifest](retry_manifest.json)
