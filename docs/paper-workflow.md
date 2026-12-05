# RhythmFlow paper workflow

**RhythmFlow: Style-Aware Motion Inbetweening via Audio-Conditioned Flow Matching** describes conditional flow matching for human motion reconstruction, in-betweening, cross-skeleton transfer, text control, and music conditioning.

- [LaTeX source](../paper/main.tex)
- [Latest PDF](https://github.com/syd127/542final/blob/paper-preview/RhythmFlow.pdf)
- [PDF source commit and build date](https://github.com/syd127/542final/blob/paper-preview/build-info.json)
- [GitHub Actions builds and RhythmFlow-Paper artifacts](https://github.com/syd127/542final/actions/workflows/build-paper.yml)
- [Existing Overleaf project](https://www.overleaf.com/project/6ac85a44ee8ab51d49cf353b)
- [Evaluation summary](../FINAL_EVALUATION_SUMMARY.md) and [audited figures](evaluation/figures/README.md)

## Edit and compile

In GitHub, edit files under `paper/`, commit to a branch, and open a pull request. Locally, open that directory in Codex or your editor. Use pdfLaTeX, latexmk, and BibTeX from TeX Live.

```sh
cd paper
latexmk -norc -pdf -bibtex -Werror -no-shell-escape -file-line-error -halt-on-error -interaction=nonstopmode -outdir=.build main.tex
```

Open `paper/.build/main.pdf` from the repository root. The appendix is included by `main.tex`. In Overleaf, select `main.tex` as the main document and pdfLaTeX as the compiler. GitHub Actions checks paper changes on pull requests and publishes the PDF from successful main builds. Each run keeps a downloadable `RhythmFlow-Paper` artifact.

## Set up the local Overleaf clone once

Use Git 2.38 or later, a full clone of this repository, and edit access to the existing Overleaf project. Open **Integrations → Git** in the project and copy its clone command. In a terminal, run the command below. Use your personal Overleaf Git token at the password prompt. Use your system credential helper if you want to save it.

```sh
git clone https://git@git.overleaf.com/6ac85a44ee8ab51d49cf353b ../542final-overleaf
```

Run the remaining commands from the root of `542final`. Each direction stages changes for review in the receiving clone. The script finds a previously shared paper snapshot and merges subsequent changes. The two repositories keep independent histories, and the sync only transfers the files under `paper/` and the Overleaf project root. Synchronization runs when a collaborator invokes these commands.

## Overleaf to GitHub

```sh
git switch main
git pull --ff-only
git -C ../542final-overleaf pull --ff-only
bash scripts/sync-paper.sh pull ../542final-overleaf
git diff --cached --check
git diff --cached --stat
git diff --cached -- paper/
```

Compile the result using the command above. If there are staged changes and the PDF is correct, commit and push.

```sh
git commit -m "Sync Overleaf paper changes"
git push origin main
```

## GitHub to Overleaf

```sh
git switch main
git pull --ff-only
git -C ../542final-overleaf pull --ff-only
bash scripts/sync-paper.sh push ../542final-overleaf
git -C ../542final-overleaf diff --cached --check
git -C ../542final-overleaf diff --cached --stat
git -C ../542final-overleaf diff --cached
```

Review and compile the staged source before committing and pushing. Compile into a directory outside the Overleaf clone to keep generated files out of the project.

```sh
(cd ../542final-overleaf && latexmk -norc -pdf -bibtex -Werror -no-shell-escape -file-line-error -halt-on-error -interaction=nonstopmode -outdir="$(mktemp -d)" main.tex)
git -C ../542final-overleaf commit -m "Sync GitHub paper changes"
git -C ../542final-overleaf push
```

If both clones had new edits, sync the merged result back in the opposite direction. If a push is rejected because someone edited the remote, fetch and integrate their changes before retrying. When both clones changed the same passage, the script names the conflicting files and leaves both working copies intact. Agree on the intended wording, apply and commit that resolution in both local copies, then rerun the sync and review the remaining changes.

## Collaborators and author details

The GitHub repository owner can invite a teammate under **Settings → Collaborators → Add people**. On Overleaf, use **Share** to invite an editor or viewer by email. The existing project permissions apply independently of GitHub. See the [Overleaf Git integration guide](https://docs.overleaf.com/integrations-and-add-ons/git-integration-and-github-synchronization/git-integration) for authentication and access.

Confirm the author names, affiliations, and email addresses in `main.tex`, and review individual contribution attribution in `sec/5_conclusion.tex` with the team before submission.
