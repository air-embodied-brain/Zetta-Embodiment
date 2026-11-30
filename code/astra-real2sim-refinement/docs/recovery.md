# Recovery and reproducibility

Each project has a SQLite revision, an on-disk scene head and a promotion journal. A project file lock serializes workers. Queued, running and waiting-for-proposal jobs prevent a second active job on the same project. Process IDs are checked together with command identity when recovering a worker.

Use `POST /v1/jobs/JOB_ID/resume` after a worker interruption. Completed jobs cannot be resumed. A live worker returns HTTP 409. Promotion journals reconcile a crash between the database commit and the scene-head write.

MuJoCo worker pools use the multiprocessing `spawn` context. Forking after creating an OpenGL context can hang; the parent may create diagnosis renders before launching new evaluation workers. Set `ASTRA_RENDER_DEVICE` and `ASTRA_RENDER_WORKERS` explicitly.

The VLA benchmark copies its evaluator into the project runtime. The original evaluator and weights remain read-only. The pinned protocol records seeds, model/config hashes, action horizon, controller settings and success rule. Only missing infrastructure-aborted samples may be recovered; completed failed tasks are not retried to improve the score. An externally interrupted rollout needs an explicit interruption reason, and its partial traces are retained.

The current ARX controller and gripper collision geometry are frozen to the supplied contract. Known convex-hull/visual mismatches are retained and reported. Recorded dataset actions are next-state proxies in this cohort; they are not independent measured actuator commands.

Long-running jobs keep logs and result files under the checkout. No recurring scheduler or notification automation is required for a running refinement worker.
