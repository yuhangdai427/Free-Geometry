#!/usr/bin/env bash
# Clone the third-party code at the exact commits used for the paper and apply our patches.
#   bash setup_third_party.sh [TARGET_DIR]      (default: ./third_party)
# None of this code is ours; each repository keeps its own licence. Our changes are the two files in patches/:
#   dvlt.patch              float64 Umeyama alignment + EVAL_SEED (shifted uniform 32-view grid for evaluation seeds 1 / 2)
#   vggt.patch              the aggregator returns the output of every layer (our VGGT adapter indexes all of them)
#                           + our Test3R port for VGGT (vggt_test3r.py, test3r_utils.py)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
T="${1:-$HERE/third_party}"
mkdir -p "$T"

get() {   # name url commit [patch]
  local name=$1 url=$2 commit=$3 patch=${4:-}
  if [ ! -d "$T/$name/.git" ]; then git clone --quiet "$url" "$T/$name"; fi
  git -C "$T/$name" checkout --quiet "$commit"
  if [ -n "$patch" ]; then
    if git -C "$T/$name" apply --check "$HERE/patches/$patch" 2>/dev/null; then
      git -C "$T/$name" apply "$HERE/patches/$patch"; echo "$name @ ${commit:0:7} + patches/$patch"
    elif git -C "$T/$name" apply --reverse --check "$HERE/patches/$patch" 2>/dev/null; then
      echo "$name @ ${commit:0:7} + patches/$patch (already applied)"
    else
      echo "$name: patches/$patch does not apply" >&2; exit 1
    fi
  else
    echo "$name @ ${commit:0:7}"
  fi
}

get dvlt             https://github.com/nv-tlabs/dvlt.git                     f59bb18259ab446a7585c4f47731a77cfdefa426 dvlt.patch
get vggt             https://github.com/facebookresearch/vggt.git             a288dd0f14786c93483e45524328726ab7b1b4ce vggt.patch
get Depth-Anything-3 https://github.com/ByteDance-Seed/Depth-Anything-3.git   bed393f28ae8bcc92677acba649c692bfcbf9878
get vggt-omega       https://github.com/facebookresearch/vggt-omega.git       48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6
get Pi3              https://github.com/yyfz/Pi3.git                          9fa3ddb3f8d53041f8b2738df404f62223bbaa7b
# baselines only
get TCO              https://github.com/cvlab-stonybrook/TCO.git              65387333877723cf99086f7f29089379dd50c59a
get LightGlue        https://github.com/cvg/LightGlue.git                     5a650c444718caffc2669dc0094cde908f42dd73
