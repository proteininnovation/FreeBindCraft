# FreeBindCraft on NVIDIA Blackwell (sm_120) — IPI internal fork

This branch (`blackwell`) makes **FreeBindCraft** (the PyRosetta-free BindCraft) run on NVIDIA
Blackwell / RTX PRO 6000 (`sm_120`). Used on IPI **gnode2**. **Validated end-to-end 2026-07-02**:
a PD-L1 binder run produced accepted designs (AF2 hallucination → OpenMM relax → ProteinMPNN → AF2
re-prediction → filters), **no PyRosetta**.

## Why the upstream install doesn't run on Blackwell

FreeBindCraft is a **pure-JAX** pipeline (colabdesign hallucination + OpenMM relax + FASPR/sc/FreeSASA;
no torch). Upstream `install_bindcraft.sh` pins **Python 3.10 + jax 0.6**, and jax 0.6 has no `sm_120`
kernels. But **jax ≥ 0.10 (which has sm_120) requires Python ≥ 3.11** — so the fix is py3.11 + jax 0.10,
plus the colabdesign jax-0.10 source patches (same family as our ColabFold/Complexa forks).

The recipe is in [`build_blackwell.sh`](build_blackwell.sh): `bash build_blackwell.sh` (py3.11 env,
cu128-free pure-jax stack, colabdesign + patches, public AF2 params). Run BindCraft with `--no-pyrosetta`.

## Changes on this branch

**FreeBindCraft's own code is unchanged.** The Blackwell fixes are applied by `build_blackwell.sh` to
the pip-installed `colabdesign` dependency (sokrypton), and are the same jax-0.10 patches as our other
forks:
- `jnp.clip` `a_min=`/`a_max=` → `min=`/`max=` (colabdesign's bundled AlphaFold).
- `colabdesign/__init__.py` shim restoring `jax.tree_map`/`tree_multimap` (→`tree_util`) and `jax.util`
  (→`jax._src.util`).
- `clear_mem`: `jax.lib.xla_bridge` → `jax.live_arrays()` (removed in jax 0.10).
- Env quirks: `matplotlib < 3.9` (keeps `cm.get_cmap` used by the plots), `joblib` (colabdesign.mpnn),
  and run with the env's `bin` on `PATH` so matplotlib finds `ffmpeg` for trajectory animations.

## Data — PUBLIC (no license, no key)

- **AF2 params** `alphafold_params_2022-12-06` (public, Google storage, ~5.3 GB) → `./params`.
- No PyRosetta license needed (OpenMM relax + FASPR side-chain packing + `sc`/FreeSASA metrics, all
  open-source, bundled in `functions/`).

## Verified (2026-07-02, gnode2)

AF2 hallucination trajectory succeeds on sm_120 (final pLDDT 0.96); full PyRosetta-free pipeline
produced **2 accepted PD-L1 binders** passing all default filters.

## Scope

Internal fork for IPI hardware. **Not** submitted upstream (by choice). Adds only `BLACKWELL.md` +
`build_blackwell.sh` on top of stock FreeBindCraft (which is itself the PyRosetta-free fork of BindCraft).
