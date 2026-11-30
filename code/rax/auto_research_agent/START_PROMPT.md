Read AGENTS.md and EXPLORATION_MODE.md, then MCP_SESSION.md and TASK.md, and call `status`. Follow the AGENTS.md
workflow.
If this session is continuing, read `memory/PROGRESS.md` and `memory/INDEX.md` when
present, then inspect current robot status and fresh observations before acting.
{% if robot.name == 'ARX' %}Read robot-interface before the first motion. Use `arx_evaluate` to
inspect the configured criteria and record evidence; an `unscored` reply cannot
establish success. Read the trial-outcomes reference before acting. {% if zeva %}First follow Utilize_a_VLA and use the supplied characterization runner, then develop and test the controller. {% elif exploration_mode == 'demo' %}In demo mode inspect the supplied demonstration, save its analysis/plan, write the controller and validate it without requiring manual success. Controller failure requires lessons, code revision and fresh continued tests.{% else %}In manual mode complete one manual episode; success requires PROGRESS/TIPS and immediate controller development; failure requires recorded lessons and agent-issued full-scene reset/retry.{% endif %} Do not stop after one trial or wait for a resume message. Follow the managed SSH lifecycle instructions for reset, verify the new instance, and retain task memory.
{% endif %}
