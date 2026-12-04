# Machine for roadmap v4 (Agent L)

Recorded 2026-11-30 at setup (`research/cia_roadmap_v4/ROADMAP.md` Section 10 decision 1: the owner's Ubuntu Legion
laptop is the project's only machine). Caps stay in GPU-h measured on this GPU.

| Item | Value |
|---|---|
| Role label | CUDA laptop (owner's Legion) |
| GPU | NVIDIA GeForce RTX 5070 Laptop GPU (compute capability 12.0) |
| VRAM | 8,151 MiB (7.53 GiB visible to torch) |
| NVIDIA driver | 595.99.02 |
| CUDA (torch build) / cuDNN | 12.8 / 9.10.02 |
| torch | 2.10.0+cu128 |
| GPU power limit | 50 W at setup (platform profile `balanced`, `nvidia-powerd` not installed, SW power cap active). 2026-11-30 02:04: the owner set the platform profile to `performance` and enabled `nvidia-powerd` (Dynamic Boost); limit then 80-108 W depending on the profile. 2026-11-30 11:05: the owner disabled `nvidia-powerd` again to limit laptop temperature (GPU peaked at 77 C at 80 W); limit back to 50 W, the setting for Q1 from 11:11 |
| Ray workaround | Ray 2.55 reads the Intel NPU (`/dev/accel0`) as a TPU and then reports no GPU, so Flower's client actors cannot start ("ActorPool is empty"). Every GPU run exports `TPU_VISIBLE_CHIPS=` (empty); environment only, no code change |
| CPU | Intel Core Ultra 7 255HX, 20 threads |
| Host RAM | 30 GiB |
| Free disk at setup | 745 GB |
| OS kernel | Linux 7.0.0-44-generic (Ubuntu) |
| Power | on AC; `sleep.target` and `suspend.target` masked |

GPU temperature and memory are logged every 60 s during runs by each package's monitor (see the package's `STATE.md`).

## Setup checks (2026-11-30)

- `master` fast-forwarded to `origin/docs/cia-roadmap-v4` (5c09e843) and pushed (decision 1's one authorized merge).
- `uv sync`; torch sees CUDA.
- `uv run pytest`: 982 passed, 2 skipped (the 5 `reproducibility` tests deselected by default).
- EuroSAT (`tanganke/eurosat`) fetched into the Hugging Face cache by the repo loader.
- `research/cia_roadmap_v4/diagnostics/`: `diagnostics.py` reproduces C1's -0.095 [-0.137, -0.053] and P3's three gates
  to 3 decimals (its own stop rule); `diagnostics.py`, `build_tables.py` and `cohort_decoding.py` regenerate every
  committed output with a largest absolute difference of 4.5e-13 (floating-point order only); 38 of 38 handoff numbers
  match; the 6 diagnostics tests pass.
