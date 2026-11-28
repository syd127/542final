#!/bin/bash
# Download everything that can be downloaded: the five motion datasets and the
# pretrained language model. Run from anywhere; files go under data/.
#
#   bash make_dataset/download.sh                    # everything
#   bash make_dataset/download.sh lafan1 weights     # only some
#
#   aistpp     5.2 h dance + music   annotations, a complete mirror of the motion, music
#   finedance  7.7 h dance + music   SMPL-H, 30 fps          research only, no redistribution
#   motorica   6.2 h dance + music   BVH, 120 fps            research only, no redistribution
#   lafan1     4.6 h general motion  BVH, 30 fps             CC BY-NC-ND 4.0
#   100style   22 h  locomotion      BVH, 60 fps             CC BY 4.0
#   weights    Phi-4-mini-instruct, 7.7 GB                   MIT
#
# ONE thing cannot be scripted: the SMPL body model needs a (free) registration at
# https://smpl.is.tue.mpg.de/ . Download "SMPL for Python" v1.1.0 and unzip it to
#   data/raw/smpl_model/SMPL_python_v.1.1.0/
#
# Everything here is for non-commercial research. Nothing under data/ may be committed.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
RAW=$ROOT/data/raw
[ $# -eq 0 ] && set -- aistpp finedance motorica lafan1 100style weights

get_aistpp() {
  # Annotations: the official release. Its motions.zip holds only 411 of 1408
  # sequences; it is still needed, to verify the mirror below bit for bit.
  mkdir -p "$RAW/aistpp_annotations" && cd "$RAW/aistpp_annotations"
  local rel=https://github.com/google/aistplusplus_dataset/releases/download/v1.0
  for f in motions.zip splits.zip ignore_list.txt; do wget -q -O "$f" "$rel/$f"; done
  unzip -q -o motions.zip -d motions && unzip -q -o splits.zip -d splits
  # The same annotations for ALL sequences, cut into 150-frame windows.
  mkdir -p "$RAW/aistpp_hf_v3" && cd "$RAW/aistpp_hf_v3"
  for i in $(seq -w 0 10); do
    wget -q -O "train-000$i-of-00011.parquet" \
      "https://huggingface.co/datasets/haiphamcse/aistpp_v3/resolve/main/data/train-000$i-of-00011.parquet"
  done
  # The 60 music tracks, from the AIST Dance DB.
  mkdir -p "$RAW/aist_music" && cd "$RAW/aist_music"
  wget -q -O wav.zip https://aistdancedb.ongaaccel.jp/v1.0.0/audio/wav.zip
  unzip -q -o wav.zip -d wav
}

get_finedance() {
  mkdir -p "$RAW/finedance" && cd "$RAW/finedance"
  # Google Drive link from the FineDance README. Named .zip, but it is a RAR5 archive.
  python -m gdown 1zQvWG9I0H4U3Zrm8d_QD_ehenZvqfQfS -O finedance.zip
  unar -q -o . finedance.zip
  # rest-pose joint positions of the SMPL-X skeleton the motion is stored on
  curl -sL -o smplx_neu_J_1.npy https://raw.githubusercontent.com/li-ronghui/FineDance/main/smplx_neu_J_1.npy
}

get_motorica() {
  mkdir -p "$RAW/motorica" && cd "$RAW/motorica"
  # The dataset README links a public SharePoint folder. Opening the share link
  # sets a cookie; the files are then served by download.aspx.
  local site=https://kth-my.sharepoint.com/personal/simonal_ug_kth_se
  local share='https://kth-my.sharepoint.com/:f:/g/personal/simonal_ug_kth_se/IgC-FlBB7gLRR5KIF4Jmsp6dAb3zrmQYayK8Xh2wVyUcoGk?e=VYwCCW'
  local jar; jar=$(mktemp)
  curl -s -L -A "Mozilla/5.0" -c "$jar" -o /dev/null "$share"
  for f in LICENSE.txt motorica_dance_dataset.zip; do
    curl -s -L -A "Mozilla/5.0" -b "$jar" -o "$f" \
      "$site/_layouts/15/download.aspx?SourceUrl=/personal/simonal_ug_kth_se/Documents/MotoricaDanceDataset/$f"
  done
  rm -f "$jar"
  unzip -q -o motorica_dance_dataset.zip
}

get_lafan1() {
  mkdir -p "$RAW/lafan1" && cd "$RAW/lafan1"
  # the repository keeps the archive in git-lfs; this URL serves the real file
  wget -q -O lafan1.zip https://media.githubusercontent.com/media/ubisoft/ubisoft-laforge-animation-dataset/master/lafan1/lafan1.zip
  unzip -q -o lafan1.zip
}

get_100style() {
  mkdir -p "$RAW/100style" && cd "$RAW/100style"
  wget -q -O 100STYLE.zip https://zenodo.org/api/records/8127870/files/100STYLE.zip/content
  unzip -q -o 100STYLE.zip -x '__MACOSX/*'
}

get_weights() {
  # Weights, config and tokenizer only. The repository's own Python files are
  # skipped on purpose: `transformers` supports this architecture natively, so
  # no downloaded code is ever executed.
  local out=$ROOT/weights/Phi-4-mini-instruct
  mkdir -p "$out" && cd "$out"
  for f in LICENSE config.json generation_config.json added_tokens.json special_tokens_map.json \
           tokenizer.json tokenizer_config.json vocab.json merges.txt model.safetensors.index.json \
           model-00001-of-00002.safetensors model-00002-of-00002.safetensors; do
    [ -s "$f" ] || curl -sL --fail -o "$f" "https://huggingface.co/microsoft/Phi-4-mini-instruct/resolve/main/$f"
  done
}

for name in "$@"; do
  echo "== $name"
  ( "get_$name" )
done
[ -d "$RAW/smpl_model/SMPL_python_v.1.1.0" ] || \
  echo "REMINDER: the SMPL model is not in $RAW/smpl_model/ yet (registration needed, see the top of this file)."
