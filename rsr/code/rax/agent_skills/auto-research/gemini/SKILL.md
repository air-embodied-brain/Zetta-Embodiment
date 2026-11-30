---
name: gemini
description: Use Gemini 3.8 Flash through MCP for text/image prompts, structured JSON output, client function calling and API usage tracking. Use for interactive prompt testing or model calls inside Python controllers.
---

# Gemini

Write your own prompts and response-processing code. The tool adds no perception
instructions, task-solving logic or action selection.
Use the `gemini_generate` tool for interactive calls; in your own Python, connect
with `ctx = Context()` (`from api.runtime import Context`) and call
`ctx.call("gemini_generate", ...)`.

## Recommended practice

Use Gemini for visual and spatial perception: identifying objects, locating them in
images, and interpreting spatial relationships. Keep a hard-coded rule only where it
is verified across layouts; colour, size and dark-pixel rules have broken on new
views. Gemini calls add cost and latency, and outputs can vary between calls.
Test other uses, such as structured decisions, before relying on them.

### Helper module

Start from [`scripts/vlm.py`](scripts/vlm.py) instead of writing your own calls. It
applies the principles below and returns `{ok, ..., why}` instead of raising:

- `check(ctx, image, question)`: a yes / no / unsure question.
- `point(ctx, image, prompt, {name: description})`: named points, as pixels.
- `segment(ctx, image, what)`: masks, as pixel polygons and a full-size mask.
- `usage()`: the calls, time and cost so far.

`image` is an image file, a BGR array, or an observation frame directory (pass
`camera=`). Load the module by path; do not copy it:

```python
import importlib.util
spec = importlib.util.spec_from_file_location("vlm", ".agents/skills/gemini/scripts/vlm.py")
vlm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vlm)
```

### Principles

- **Send small images.** Downscale to about 640 px wide JPEG. A full-size request
  timed out after about 65 s and held a large budget reservation.
- **Use Gemini for 2-D questions; use depth for 3-D ones.** Gemini is reliable for
  identity, visibility, gross state, points and masks. It is not reliable for small
  3-D changes such as "lifted?" or "touching?"; measure those with depth only when
  per-pixel depth and geometry are available. Otherwise record uncertainty and use
  supported measured state{% if robot.name == 'ARX' %}; controller code and execution
  assistance must not use evaluator feedback as a substitute. Escalate uncertainty
  with observation evidence{% else %} or evaluator feedback{% endif %}; do not treat
  a visual guess as a measurement.
- **Know the coordinate format.** Points and `box_2d` come back as [y, x],
  normalized to 0-1000 over the full image. Polygon masks usually come back as
  [y, x] too, even when the prompt asks for [x, y]; decide the order per answer by
  which reading falls inside `box_2d`. Draw a new prompt's output on the image once
  before trusting it.
- **Ask for more geometry, not less.** Several points or a segmentation mask
  survive a hard view better than two points.
- **Calls are serialized with robot calls.** A pending Gemini call delays robot
  tools, so ask between motions.{% if robot.name == 'ARX' %} In continuous simulation mode, physics and recording continue during the API call while robot targets hold. The scene is not frozen; revalidate time-sensitive observations afterward.{% endif %}
- **Treat a failure as no answer.** A timeout, a refusal or a truncated reply means
  no answer. Check `budget` and stop calling when little remains.

### Pointing for triangulation

Ask for the same named, distinctive point on the target in each camera view.
{% if metric_localization %}
Accept the answers only when `{{ robot.pixel }}` places them at the same base-frame
point (small spread between views and in the local depth).
{% else %}
Accept the answers only when every view marks the same physical feature, and
confirm with measured motion as in [object-localization](../object-localization/SKILL.md).
Keep a non-Gemini fallback.

{% endif %}
## MCP usage

The tool follows OpenRouter's **chat-completions** format, not the Google SDK's
`contents`/`generationConfig` format. Read [API reference](references/api.md) for
request fields, structured-output schemas, conversation history and a complete
function-calling round trip. Supply only fields you need. The model and credentials
are fixed for you.

For a visual prompt from Python:

```python
import base64
import json
from pathlib import Path

png_bytes = Path("output/crop.png").read_bytes()  # Or in-memory PNG bytes.
image = {"type": "image", "mimeType": "image/png",
         "data": base64.b64encode(png_bytes).decode("ascii")}
reply = ctx.call("gemini_generate", messages=[{
    "role": "user",
    "content": [
        {"type": "text", "text": "Describe the visible objects and their relative positions."},
        image,
    ],
}], max_tokens=256)
result = json.loads(reply["content"][0]["text"])
print(result["message"], result["usage"], result["budget"])
```

`max_tokens` covers reasoning as well as the visible answer; even a one-word reply
spends tokens on reasoning, and 2048 has truncated a pointing answer. Start with the helper default `max_tokens=16384`; this ceiling
requires sufficient provider credit. Control reasoning with `reasoning.effort`
(`minimal` for segmentation, `low` for pointing and checks).
`finish_reason="length"` means the answer is incomplete: revise the request before
trying again; never act on a partial answer.

Use ordinary Python for file reads, image processing and base64 encoding. For JPEG,
set `mimeType` to `image/jpeg`.
Any readable workspace image works.
The tool accepts image bytes, not file paths or remote URLs. No SDK helper is needed.
Do not print large base64 payloads into agent context just to pass them back.

For a live image, reuse an image content block returned by `ctx.call("{{ robot.observe }}")`
directly (select the intended camera from the response order/metadata).

Limits: eight images per call, 4 MiB per image, 8 MiB total, at most 4096×4096
pixels per image; PNG/JPEG only, no animation. Resize or compress locally if needed.
Supplied images are controller input, not trusted evidence of task success.
The tool calls Gemini 3.8 Flash through OpenRouter; credentials stay with the host
robot service. Results contain `message`, `finish_reason`, `usage`, `cost_usd`
and cumulative/remaining `budget`; missing provider cost is `null`.
Spending is capped; see [Spending limit](references/api.md#spending-limit), and check
the returned `budget` before further calls. Function requests in
`message.tool_calls` are data, never automatically executed. Validate and dispatch
them in your script; robot actions still go through robot MCP. Preserve the whole
assistant message, including `reasoning_details`, when returning tool results.

{% if robot.name == 'ARX' %}
## Local SSH controllers

Read [conditional control](../../task/autonomous-control/references/conditional-control.md)
and [geometry estimation](../../task/autonomous-control/references/geometry-estimation.md).
Use supplied ctx; do not create a second context inside a primitive. The host owns
OpenRouter credentials and proxy settings. No direct Google SDK/key is used.
The helper accepts inline MCP image dictionaries, BGR arrays or local image files.
Image filenames on H20 are not local paths. For named camera directories it supports
PNG or JPEG; do not include depth images as RGB. Verify local NumPy/OpenCV imports.

Example (image and metadata are selected by the caller for the same camera/frame):
```python
result = vlm.point(ctx, rgb_block, "Locate the visible cup rim, not its handle.",
                   points={"rim": ("well-separated visible rim points", 6)},
                   flags={"visible": "enough of the rim is visible to localize"})
```
Check result.ok, visibility and landmark coverage. Returned pixels refer to the
input RGB block's image, not necessarily the original sensor resolution. Apply
its display-to-full-image transform once, reject out-of-bounds pixels, then call
arx_pixel_to_position on the matching frame/camera. Fit and validate a rim model;
never directly treat a polygon center or average surface depth as a grasp pose.
In normal operation code makes these calls and decides from checked results; the
session agent is invoked only when evidence or recovery remains unresolved.
{% endif %}

## Output ceiling and provider credit

The vision helpers default to 16384 output tokens, including reasoning. Their check,
point, segment and ask functions accept an explicit max_tokens override. Large
ceilings can cause OpenRouter HTTP 402 even when a small request succeeds: a key
spending limit is not the same as account credit. Do not blindly repeat a rejected
request. A provider message identifying an unaffordable output ceiling may justify
a smaller bounded request; otherwise report the billing blocker. Truncated output
is never usable for robot action. Narrow the schema/question or adjust reasoning
before requesting a larger ceiling. Track host reservations separately from actual
provider usage; errors may retain a conservative host budget reservation.

## Bounded transient retries

The shared helpers retry only `gemini_generate`, at most twice after 2 and 4 seconds,
with the exact same image and prompt. Retryable structured provider failures are
IncompleteRead, disconnect/reset, timeout, and HTTP 408/429/500/502/503/504.
Authentication, credit (402), validation, refusal, truncation and malformed answers
are not automatically retried. SSH errors are not provider errors.

For custom requests use `reply, failures = vlm.generate_with_retry(ctx, **arguments)`;
`retry_delays=()` disables retries for ablation. Do not add an outer retry loop.
The normal check/point/segment helpers include this mechanism. Results carry
`attempts` and `retry_failures`; failed attempts are also logged to the controller log.
Each attempt passes through host budget enforcement; uncertain failed-request
reservations remain charged/reserved, and successful cost is not total retry cost.

Never rerun a controller stage containing motion to retry perception. Keep the
captured image and matching depth/frame ID, retry only perception, then verify that
the scene has not changed before using its geometry for motion. After exhaustion,
preserve the checkpoint and report the provider blocker; do not reset the scene.
