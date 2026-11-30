# WipeWhiteboard runtime

The confined copy uses the stock heartbeat commit barrier and the stock
`arx.zeva`, `arx.move_eef`, and `arx.set_gripper` tool registry. Generic
critic mode permits an Interaction role without the optional pen backend.
For matched runs, both arms use this runtime. The pure factory always returns
None. The rule factory evaluates the frozen snapshot on committed state.

The current host supports a single bound relative move and fresh handback.
Sequential rollback and takeover are recorded separately if the reviews find
them justified. They require separately verified multi-action support before
they can be counted as live executions.

For display and review, `geometry.wipe` records the board transform, the
right-arm base transform, recent physical eraser-board contact, and the live
ink fraction. They are private simulator records. On initial episodes that
started ahead of this opt-in instrumentation, the board geometry proxy
estimates first possible contact and the camera views disambiguate it.
