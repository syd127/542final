# RhythmFlow report

LaTeX source for the RhythmFlow report, on the CVPR author-kit template (`cvpr.sty`,
`ieeenat_fullname.bst`). The entry point is `main.tex`; sections are in `sec/` and
figures in `fig/`.

Build with pdfLaTeX and BibTeX:

```bash
cd paper
latexmk -pdf -bibtex -outdir=.build main.tex
```

Every push to `main` that touches `paper/` is compiled by
[`.github/workflows/build-paper.yml`](../.github/workflows/build-paper.yml). This folder
is kept in step with the Overleaf project by `scripts/sync-paper.sh`; see
[docs/paper-workflow.md](../docs/paper-workflow.md) for the workflow and
[REVISION_NOTES.md](REVISION_NOTES.md) for the evidence behind the current revision.
