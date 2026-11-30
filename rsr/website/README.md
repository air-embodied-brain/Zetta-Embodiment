# Zetta-RSR website

The website source lives beside the RSR code on `Zetta-Embodiment` branch `feat/rsr`, under `rsr/website/`.

## Preview locally

```bash
cd rsr/website
python3 -m http.server 8080 --bind 127.0.0.1
```

## Deploy separately

The deployment destination is **air-embodied-brain/Zetta-RSR**, branch **gh-pages**, folder **/ (root)**. This is separate from the original Zetta website. No existing Zetta Pages source or deployment workflow is changed.

When you explicitly want to publish, run:

```bash
bash rsr/website/deploy.sh
```

The script uses your existing Git credentials, updates only that separate repository's gh-pages branch, and does not force-push. Enable GitHub Pages in the **Zetta-RSR repository** with source **Deploy from a branch → gh-pages → / (root)**. Its project URL will be `https://air-embodied-brain.github.io/Zetta-RSR/`.

The site is static and needs no build step. `.nojekyll` is included. The deployment script is manual; merely committing or pushing feat/rsr does not deploy anything.
