# WipeWhiteboard v14 step 1,800 report

The task succeeds with less than 10% of initial visible ink remaining.

| Phase | Pure VLA passed | Rule + VLA passed | Pure median ink left | Rule median ink left | Physical interventions |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Round 1](round-01/review.md) | 1/10 | 1/10 | 79.8% | 97.1% | 7 |
| [Round 2](round-02/review.md) | 0/10 | 1/10 | 83.6% | 84.0% | 10 |
| [Round 3](round-03/review.md) | 1/10 | 1/10 | 100.0% | 33.5% | 10 |
| [Round 4](round-04/review.md) | 2/10 | 1/10 | 69.6% | 51.0% | 9 |
| [Round 5](round-05/review.md) | 2/10 | 1/10 | 69.3% | 49.7% | 10 |

All five rounds and all five reviews are complete. Exploration totaled 50 pure-VLA and 50 intervention episodes. Pure VLA passed 6/50 and the evolving rule arms passed 5/50. These five rule versions do not establish improved pass robustness.

The selected collection candidate is the exact Round 5 executable under knowledge/after-round-05. It improved physical contact and remaining-ink coverage, but scored 1/10 versus 2/10 pure in its own cohort. Deployment validation on the eight originals has not been run.
