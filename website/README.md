# Zetta-RSR website

The website source is `website/` on the `feat/rsr` branch of **air-embodied-brain/Zetta-Embodiment**. No separate website repository or gh-pages branch is required.

## One-time GitHub setup

1. Open Zetta-Embodiment → Settings → Pages.
2. Set Build and deployment → Source to **GitHub Actions**.
3. If the github-pages environment restricts deployment branches, allow **feat/rsr** in Settings → Environments → github-pages.

This deploys the project site at:

https://air-embodied-brain.github.io/Zetta-Embodiment/

GitHub provides one Pages site per repository. This project URL is separate from the original Zetta website hosted by its other repository. Do not use this deployment alongside a different Pages site in Zetta-Embodiment itself.

## Publish

Commit website changes on feat/rsr, then run:

```bash
git push origin feat/rsr
```

Alternatively, run `bash website/deploy.sh` from this checkout. It checks the branch and working tree and pushes only feat/rsr. The `Deploy RSR website` workflow automatically publishes website changes from that push. It also runs when its workflow file changes. No changes to main are needed.

Watch the workflow under the repository's Actions tab. It uploads only website/, not the simulation scenes or codebase. The site is static; no build step is needed.

## Local preview

```bash
cd website
python3 -m http.server 8080 --bind 127.0.0.1
```
