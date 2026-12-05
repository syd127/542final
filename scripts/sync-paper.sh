#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 || ( "$1" != pull && "$1" != push ) ]]; then
  echo "Usage: bash scripts/sync-paper.sh {pull|push} <overleaf-clone>" >&2
  exit 2
fi

research=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
overleaf=$(git -C "$2" rev-parse --show-toplevel)

if [[ ! -f "$research/paper/main.tex" || ! -f "$overleaf/main.tex" ]]; then
  echo "Expected paper/main.tex in 542final and main.tex in the Overleaf clone." >&2
  exit 1
fi

for repo in "$research" "$overleaf"; do
  if [[ -n $(git -C "$repo" status --porcelain) ]]; then
    echo "Commit or set aside local changes in $repo before syncing." >&2
    exit 1
  fi
done

github_tree=$(git -C "$research" rev-parse HEAD:paper)
overleaf_tree=$(git -C "$overleaf" rev-parse 'HEAD^{tree}')
if [[ "$github_tree" == "$overleaf_tree" ]]; then
  echo "Both clones have the same paper source."
  exit 0
fi

# Match committed snapshots by tree, so GitHub and Overleaf keep separate histories.
overleaf_history=$(git -C "$overleaf" log --first-parent --format=%T HEAD)
github_history=$(git -C "$research" log --first-parent --format=%H HEAD -- paper)
base=
while IFS= read -r commit; do
  [[ -n "$commit" ]] || continue
  if tree=$(git -C "$research" rev-parse --verify "$commit:paper" 2>/dev/null) &&
     grep -Fxq "$tree" <<< "$overleaf_history"; then
    base=$tree
    break
  fi
done <<< "$github_history"

if [[ -z "$base" ]]; then
  echo "No shared paper snapshot was found. Fetch full histories and check that the initial shared snapshot is present." >&2
  exit 1
fi

if [[ "$1" == pull ]]; then
  source=$overleaf
  target=$research
  source_tree=$overleaf_tree
  target_tree=$github_tree
  target_path=--directory=paper
else
  source=$research
  target=$overleaf
  source_tree=$github_tree
  target_tree=$overleaf_tree
  target_path=
fi

if [[ "$source_tree" == "$base" ]]; then
  echo "There are no incoming paper changes in this direction."
  exit 0
fi

# Import the incoming paper tree as objects, without importing commits or refs.
printf '%s\n' "$source_tree" | git -C "$source" pack-objects --stdout --revs |
  git -C "$target" unpack-objects

# Give Git a common ancestor for a three-way merge in the paper's namespace.
# These temporary commits have no refs and are never pushed.
export GIT_AUTHOR_NAME='Paper sync' GIT_COMMITTER_NAME='Paper sync'
export GIT_AUTHOR_EMAIL='paper-sync@localhost' GIT_COMMITTER_EMAIL='paper-sync@localhost'
base_commit=$(git -C "$target" commit-tree "$base" -m 'Shared paper snapshot')
ours=$(git -C "$target" commit-tree "$target_tree" -p "$base_commit" -m 'Current paper')
theirs=$(git -C "$target" commit-tree "$source_tree" -p "$base_commit" -m 'Incoming paper')
if ! merge=$(git -C "$target" merge-tree --write-tree --name-only "$ours" "$theirs"); then
  printf '%s\n' "$merge" >&2
  echo "Resolve the reported files in both clones, commit the resolutions, and rerun the sync." >&2
  exit 1
fi
if [[ "$merge" == "$target_tree" ]]; then
  echo "The destination already contains the incoming changes."
  exit 0
fi

git -C "$target" diff --binary --full-index --no-renames "$target_tree" "$merge" |
  git -C "$target" apply --index ${target_path:+"$target_path"}
git -C "$target" status --short
echo "Review and commit the staged paper changes in $target."
