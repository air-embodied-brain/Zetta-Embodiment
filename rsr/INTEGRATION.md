# RSR integration

- Source repository: Zetta-Embodiment, branch feat/rsr.
- Self-contained code, scenes and learning entrypoints: rsr/.
- Website: rsr/website/.
- Separate website publishing target: air-embodied-brain/Zetta-RSR, gh-pages branch.
- Existing root runtime, existing Zetta website and existing deployment workflows are unchanged; the root README gains a module link.
- No push or deployment is performed as part of this local commit. Run the website's explicit deploy command only when ready to publish.
- Run `python3 tools/relocate.py` from rsr/ after cloning to rebase portable configuration paths. Existing export copies are left intact.
