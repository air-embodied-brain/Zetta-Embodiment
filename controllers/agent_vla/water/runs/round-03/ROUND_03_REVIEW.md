# PourWater v3 Round 3

The rule arm succeeded on **7/10** layouts and pure VLA on **5/10**. Layouts 05 and 06 succeeded only with rules. Five pairs succeeded in both conditions, and three failed in both. All twenty trials used the same step-900 policy, RTC wrapper, seeds and task budgets. The evaluator required two 5 cm lifts, at least 40% capture while the cup was upright, and cumulative spill strictly below 5%. [Frozen manifest](manifest.json), [verified result and frame counts](evidence/scores.json), [matched layout outcomes](evidence/layout_deltas.json)

| Outcome | Pure VLA | Rules |
| --- | ---: | ---: |
| Full task success | 5/10 | 7/10 |
| Mean task score | 0.733 | 0.800 |
| Mean terminal capture | 46.50% | 53.25% |
| Mean terminal spill | 9.52% | 2.88% |
| Kettle reached 5 cm | 9/10 | 9/10 |
| Pour reached water criteria at exit | 6/9 reached | 8/9 reached |
| Kettle jaw opened after pour | 9/9 reached | 9/9 reached |
| Kettle tipped after jaw opening | 0/9 reached | 0/9 reached |
| In-sequence cup Contact reached | 9/10 | 9/10 |
| Cup reached 5 cm | 7/9 in sequence | 7/9 in sequence |

The ten new layouts came from the authorized sources with sampling seed 20261118. Both arms used reset seed 0 and inference seed 42. All ten resets passed physical validation. Each pair matched the measured initial kettle, cup and wrist positions. The largest mean per-view reset image difference was 1.565 on a 0–255 scale, and the largest first action target difference was 0.0130 in command units. Pre-intervention differences remain possible at matched inputs. [Paired initial reset and RTC audit](evidence/paired_reset_and_rtc.json), [initial images and target differences](evidence/paired_start_differences.json)

Both stage tables use each trial's own committed observations across kettle Contact, pour Interaction, kettle Release and cup Contact. The journals and traces include both measured arms. Across 11,320 committed observations including the resets, the 100 verified videos align at 20 fps. Each trial has a combined three-view, the three individual policy views and an external view. [Pure stage table](STAGE_OUTCOMES_PURE.md), [rule stage table](STAGE_OUTCOMES_RULES.md), [paired video sheets](evidence/pair_sheets)

## Terminal water and score

| Layout | Pure capture | Pure spill | Pure score | Rule capture | Rule spill | Rule score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [layout-01](evidence/pair_sheets/layout-01.jpg) | 49.79% | 0.77% | 1.000 | 56.90% | 0.49% | 1.000 |
| [layout-02](evidence/pair_sheets/layout-02.jpg) | 0.00% | 51.63% | 0.667 | 35.42% | 19.11% | 0.333 |
| [layout-03](evidence/pair_sheets/layout-03.jpg) | 51.20% | 1.66% | 1.000 | 52.04% | 1.35% | 1.000 |
| [layout-04](evidence/pair_sheets/layout-04.jpg) | 55.76% | 3.38% | 1.000 | 62.72% | 1.79% | 1.000 |
| [layout-05](evidence/pair_sheets/layout-05.jpg) | 37.31% | 26.16% | 0.667 | 68.50% | 0.46% | 1.000 |
| [layout-06](evidence/pair_sheets/layout-06.jpg) | 65.79% | 1.18% | 0.667 | 60.66% | 0.90% | 1.000 |
| [layout-07](evidence/pair_sheets/layout-07.jpg) | 0.00% | 0.00% | 0.000 | 0.00% | 0.00% | 0.000 |
| [layout-08](evidence/pair_sheets/layout-08.jpg) | 74.94% | 0.48% | 1.000 | 67.29% | 1.25% | 1.000 |
| [layout-09](evidence/pair_sheets/layout-09.jpg) | 62.16% | 9.47% | 0.333 | 63.39% | 2.78% | 0.667 |
| [layout-10](evidence/pair_sheets/layout-10.jpg) | 68.09% | 0.44% | 1.000 | 65.60% | 0.63% | 1.000 |

## Stage and intervention review

- **Kettle Contact.** Both conditions on layout 07 closed the right jaw near the handle. Their maximum lifts were 2.1 cm pure and 2.5 cm with rules. The kettle stayed below the 5 cm milestone, so pour and in-sequence Release were unreached. Pure VLA later contacted the empty cup out of order. The paired upstream miss supports tracking the actual load-bearing contact across layouts. [Layout 07 videos](evidence/pair_sheets/layout-07.jpg), [stage geometry](STAGE_OUTCOMES_RULES.md)
- **Pour Interaction, timing and detection.** R01 monitored all nine reached rule-arm pours and journaled their first flow. Four first checks triggered and five initially continued. Later dry monitoring produced four additional requests. In layout 04, the two positive raw radii were 26.25 and 25.97 mm, both under 26.5 mm, while the projected aperture edge reached 34.03 and 34.06 mm. The first move completed, but the renewed request met flow four steps into motion. Late requests in layouts 02 and 09 also met flow during ownership, at eight and three stock steps respectively. All three went through known-failure handback. [Live checks](evidence/live_check_coverage.json), [trigger and first-flow geometry](evidence/stock_motion_outcomes.json)
- **Pour Interaction, measured action and outcomes.** Eight R01 positives made ten physical right EEF calls. Five requests completed dry with measured inward movement and safe final projected alignment. Two requests executed two stock segments. Layout 05 moved 20.20 mm inward before flow, and matched pour-exit spill fell from 26.10% pure to 0.31% rules, leading to full success. Layout 08 moved 20.39 mm inward with two dry segments. Both conditions succeeded, with higher spill in the adjusted arm. Layout 02 still overspilled in both conditions. Layout 09 crossed the water threshold in the rule arm after its late interrupted move, then missed the cup lift. Layout 06 passed the water criterion in both arms. The rule-arm cup lift later succeeded with nominal VLA and no left tool motion, so that full-task gain cannot be assigned to a cup rollback. [Motion receipts](evidence/stock_motion_outcomes.json), [paired outcomes](evidence/paired_scores.csv), [layout 05 views](evidence/pair_sheets/layout-05.jpg), [layout 06 views](evidence/pair_sheets/layout-06.jpg)
- **Kettle Release.** Every reached release opened the jaw, and none of its kettles later crossed 45° tilt. The kettle tip observed in Round 2 did not recur in these 18 released episodes. The existing H05 remains observational. [Both stage tables](STAGE_OUTCOMES_RULES.md), [Round 2 review](../round-02/ROUND_02_REVIEW.md)
- **Cup Contact, timing and detection.** R02 opened 11 assessment windows across nine in-sequence rule episodes. It continued on 35 observations in layout 02 where capture was 35.42% and cumulative spill 19.11%, outside its retry budget. Its sole live positive occurred in layout 09 at obs-483 with a supported cup, 68.83% capture and 2.78% spill. The two pure in-sequence missed lifts were layouts 06 and 09. Layout 06 shows an in-budget missed-lift signature only in pure VLA, and layout 09 missed in both conditions. Pure layout 02 lifted before losing the remaining water, having already exceeded the spill limit during the pour. [Live checks](evidence/live_check_coverage.json), [pure cup evidence](STAGE_OUTCOMES_PURE.md), [layout 02 views](evidence/pair_sheets/layout-02.jpg)
- **Cup Contact, action and retry.** Layout 09 attempted the stock left opening. The shortest pregrasp return required up to 192 physical steps while 153 remained, so it was rejected before any stock left write. Fresh VLA executed 30 steps from the same measured observation and continued retrying. The rule arm reached at most 4.33 cm cup lift. The scored cohort therefore exercised the prewrite budget handback, while physical route restoration was verified separately in Isaac. The measured-open elevated diagnostic completed nine stock return segments and restored the wrist within 0.029 mm. In the replanning challenge, an authored collision prim blocked a prequalified direct segment. Cooked geometry identified the intersection, the controller requalified 13 elevated segments from the measured pose, restored the wrist within 0.092 mm, and handed back to fresh VLA. These diagnostics used separately hashed extended horizons and an isolated obstruction. Scored trials used the original task horizons and scene assets. [Layout 09 stock and RTC receipt](evidence/rules/layout-09.rtc_audit.json), [remaining budgets and candidate routes](evidence/left_return_routes.json), [Isaac diagnostic receipts](smoke/changed_paths.json)

## Ownership and RTC

All nine live positives invoked the intended stock tool. Eleven calls produced 209 physical steps. One rejected left opening made zero writes, and the other arm's requested targets stayed fixed across the stock sequences. No VLA began while the stock controller owned motion. All nine handbacks used fresh inference with committed VLA steps at the recorded observation. The pure arm recorded ten initial inferences and 187 nominal RTC continuations. The rule arm recorded ten initial inferences, nine handback inferences and 166 nominal continuations. The pure arm invoked only VLA or episode finish. [RTC audit](evidence/rtc_parity.json), [motion and reentry audit](evidence/stock_motion_outcomes.json)

## Frozen revisions

H01 and R01 retain the dry two-segment adjustment and now propose testing whether measured approach velocity and stock plan duration can reveal a viable renewed correction before flow. All three late requests began dry and exhausted the dry window. H02 and R02 retain measured-open replanning and the water budget. Layout 09 motivates testing a nearer, cooked-clear retry pose where full restoration cannot fit the existing physical horizon. H03 records the paired kettle retention miss and H04 records later water loss separately from missed lifts. H05 stays open because no post-release tip recurred. The baseline in-sequence pour failure rate was 3/9 reached and the in-sequence cup lift failure rate was 2/9 reached. The measured dry adjustment succeeded in several trials, so the next proposals retain it and target the late failures. [Revised hypotheses](knowledge/after-round-03/hypotheses.yaml), [revised rules](knowledge/after-round-03/rules.yaml)

Round 3 review is complete. The next rule snapshot is proposal-only. Stopped before Round 4.
