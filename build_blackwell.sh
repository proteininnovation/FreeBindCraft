#!/usr/bin/env bash
# FreeBindCraft on NVIDIA Blackwell (sm_120) — PyRosetta-FREE BindCraft. VALIDATED end-to-end
# 2026-07-02 on IPI gnode2 (AF2 hallucination -> OpenMM relax -> MPNN -> AF2 re-predict -> accepted
# PD-L1 binders). Pure-JAX (colabdesign), no torch. The upstream install_bindcraft.sh uses py3.10 +
# jax 0.6 (no sm_120); Blackwell needs py3.11 + jax 0.10 + colabdesign jax-0.10 patches. All model
# data is PUBLIC (AF2 2022-12-06 params, no key).
#   usage: bash build_blackwell.sh [ENV_DIR]     (default ./.venv-blackwell)
set -eo pipefail
REPO="$(cd "$(dirname "$0")" && pwd)"
ENV="${1:-$REPO/.venv-blackwell}"
PY="$ENV/bin/python"; PIP="$ENV/bin/pip"
command -v mamba >/dev/null 2>&1 && CONDA=mamba || CONDA=conda
[ -x "$PY" ] || "$CONDA" create -y -p "$ENV" python=3.11        # jax 0.10 needs py>=3.11

# [1] non-jax conda deps (matplotlib<3.9 keeps cm.get_cmap; jax installed via pip for the cuda build):
"$CONDA" install -y -p "$ENV" -c conda-forge \
  pip pandas "matplotlib<3.9" "numpy<2.0.0" biopython scipy pdbfixer openmm seaborn libgfortran5 tqdm \
  ffmpeg fsspec py3dmol cuda-nvcc cudnn
# [2] jax 0.10 (cuda12, sm_120) + jax-ecosystem deps:
"$PIP" install "jax[cuda12]==0.10.2"
"$PIP" install dm-haiku flax chex dm-tree ml-collections immutabledict optax joblib
# [3] ColabDesign (sokrypton) + freesasa:
"$PIP" install "git+https://github.com/sokrypton/ColabDesign.git" --no-deps
"$PIP" install freesasa
# [4] bundled free-version binaries (sc/dssp/FASPR):
chmod +x "$REPO"/functions/sc "$REPO"/functions/dssp "$REPO"/functions/FASPR 2>/dev/null || true
# [5] AF2 params 2022-12-06 (PUBLIC, ~5.3 GB) -> ./params:
mkdir -p "$REPO/params"
if [ ! -f "$REPO/params/params_model_1_multimer_v3.npz" ]; then
  wget -qO "$REPO/params/af2.tar" "https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar"
  tar -xf "$REPO/params/af2.tar" -C "$REPO/params" && rm -f "$REPO/params/af2.tar"
fi
# [6] patch colabdesign for jax 0.10 (clip min/max + tree_*/util shim + clear_mem->live_arrays):
SP=$("$PY" -c "import colabdesign,os;print(os.path.dirname(colabdesign.__file__))")
sed -i 's/a_min=/min=/g; s/a_max=/max=/g' \
  "$SP/af/loss.py" "$SP/af/alphafold/model/modules.py" "$SP/af/alphafold/model/modules_multimer.py" 2>/dev/null
"$PY" - "$SP" <<'PY'
import sys, os
p = os.path.join(sys.argv[1], "__init__.py"); s = open(p).read()
shim = ('import jax as _jx, jax._src.util as _ju\n'
        'for _n in ("tree_map","tree_flatten","tree_leaves","tree_unflatten","tree_structure","tree_all"):\n'
        '  if not hasattr(_jx,_n) and hasattr(_jx.tree_util,_n): setattr(_jx,_n,getattr(_jx.tree_util,_n))\n'
        'if not hasattr(_jx,"tree_multimap"): _jx.tree_multimap=_jx.tree_util.tree_map\n'
        'if not hasattr(_jx,"util"): _jx.util=_ju\n')
if "tree_multimap=_jx.tree_util" not in s: open(p, "w").write(shim + s)
u = os.path.join(sys.argv[1], "shared", "utils.py"); us = open(u).read()
old = "  backend = jax.lib.xla_bridge.get_backend()\n  if hasattr(backend,'live_buffers'):\n    for buf in backend.live_buffers():\n      buf.delete()"
new = "  try:\n    for arr in jax.live_arrays(): arr.delete()\n  except Exception:\n    pass"
if old in us: open(u, "w").write(us.replace(old, new))
print("colabdesign patched for jax 0.10")
PY
"$PY" -c "from colabdesign import mk_afdesign_model, mk_mpnn_model; import jax; print('OK — colabdesign on jax', jax.__version__)"
cat <<EOF
=== FreeBindCraft (Blackwell) ready in $ENV.
  Run (activate env so ffmpeg/binaries are on PATH), PyRosetta-free:
    conda activate $ENV   # or: export PATH=$ENV/bin:\$PATH
    python -u ./bindcraft.py --settings ./settings_target/YOURTARGET.json \\
      --filters ./settings_filters/default_filters.json \\
      --advanced ./settings_advanced/default_4stage_multimer.json --no-pyrosetta
EOF
