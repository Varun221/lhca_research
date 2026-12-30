#!/usr/bin/env bash
# Build the training environment (ALFWorld + Sokoban + BabyAI).
#
# Prereq: create and activate a conda env first (system libs + python only):
#   conda create -y -n lhca python=3.10 openjdk=11 mkl faiss-cpu
#   conda activate lhca
# Then, from anywhere in the repo:
#   bash install.sh
#
# Idempotent: re-running only installs what is missing / mismatched.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"
REQ=requirements.txt

# These deps are installed out of band by this script and must NOT be in $REQ.
# If `pip freeze` ever put them back, `pip install -r` would source-build
# flash-attn (~30 min), fail to resolve vllm (its yanked xgrammar==0.1.16 pin),
# reinstall faiss over the conda build, or pin verl to an old git rev.
if grep -qE '^(flash-attn @|faiss @|vllm==|-e git\+)' "$REQ"; then
  echo "ERROR: $REQ contains a line handled by install.sh (flash-attn / faiss / vllm / -e verl)." >&2
  echo "       Remove it — see the header comment in that file." >&2
  exit 1
fi

# 1. torch first: ABI anchor for flash-attn / xformers / vllm
pip install torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124

# 2. flash-attn: no PyPI wheel exists for this torch/cuda/abi combo (a plain
#    install source-builds for ~30 min). Fetch the release wheel into a per-user
#    cache and install from the local file — this also sidesteps pip's
#    cross-device-link bug on boxes where its cache and the env are on different
#    filesystems.
FA_URL="https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.3/flash_attn-2.7.3+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
FA_CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/lhca"
mkdir -p "$FA_CACHE"
FA_WHL="$FA_CACHE/$(basename "$FA_URL")"
[ -f "$FA_WHL" ] || wget -qO "$FA_WHL" "$FA_URL"
pip install "$FA_WHL"

# 3. the rest of the freeze. --extra-index-url resolves torchvision/torchaudio
#    +cu124; numpy==1.26.4 is pinned in the freeze (vllm 0.8.2 needs numpy<2);
#    setuptools==80.10.2 is pinned because gym_sokoban imports pkg_resources,
#    which setuptools dropped from its bundle in 81.0.0.
pip install -r "$REQ" --extra-index-url https://download.pytorch.org/whl/cu124

# 4. vllm without its deps (all installed in step 3): it hard-pins
#    xgrammar==0.1.16, yanked from PyPI; the freeze's xgrammar==0.1.17 runs fine.
pip install vllm==0.8.2 --no-deps

# 5. this repo's verl, editable, last
pip install -e . --no-deps

# 6. ALFWorld game/PDDL files + MaskRCNN detector -> ~/.cache/alfworld (~2.3 GB).
#    alfworld-download deletes the zips after extracting, so it re-downloads on
#    every run; guard on the extracted data dir to stay idempotent.
ALFWORLD_DATA="${ALFWORLD_DATA:-$HOME/.cache/alfworld}"
if [ ! -d "$ALFWORLD_DATA/json_2.1.1" ]; then
  alfworld-download
fi

python - <<'EOF'
import importlib
mods = ["torch", "numpy", "flash_attn", "vllm", "xformers", "transformers",
        "gymnasium", "minigrid", "gym_sokoban",
        "alfworld", "textworld", "verl.trainer.main_ppo"]
for m in mods:
    importlib.import_module(m)
print(f"env OK - {len(mods)} imports")
EOF

cat <<'EOF'

Done. Three `pip check` warnings are expected and benign:
  - "vllm 0.8.2 has requirement xgrammar==0.1.16, but you have 0.1.17"
    (0.1.16 was yanked from PyPI; 0.1.17 works)
  - "decord 0.6.0 is not supported on this platform"
    (vllm video extra, unused here)
  - "textworld 1.7.0 is not supported on this platform"
    (wheel platform tag; ALFWorld imports and runs)
EOF
