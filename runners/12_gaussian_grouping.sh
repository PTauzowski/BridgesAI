#!/usr/bin/env bash
# Gaussian Grouping: 3D Gaussians with an identity code per Gaussian, trained on our images and class maps.
#
# Paper: Section 3.10, Tables 9 to 12, Figures 15 to 17. Three seeds, about 1 h per seed.
# Install it first: baselines/gaussian_grouping/README.md. Our patch adds only a reader for the cameras and class maps.
# Output: $RUNS/baselines/gaussian-grouping/s<seed>/{model/,renders/,package/,evaluation.json}. Needs: 00.
set -euo pipefail
cd "$(dirname "$0")/.."; source runners/config.sh; source runners/lib.sh

git -C "$GG_ROOT" apply -R --check "$PWD/baselines/gaussian_grouping/gg_icshm.patch" 2>/dev/null \
  || { log "apply baselines/gaussian_grouping/gg_icshm.patch in $GG_ROOT first"; exit 1; }
for s in $SEEDS; do gaussian_grouping $s; done
log "done"
