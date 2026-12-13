# NidhoggAI

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

An open-source AI for all 5 *Nidhogg* maps (**Castle, Mines, Clouds, Wilds, and Cemetery**). Works on **any Windows 10/11 64-bit PC or laptop** (Intel, AMD, NVIDIA, or integrated graphics — **no GPU or coding tools required to play**).

> **Offline / Local Play Only:** Built strictly for offline practice, local exhibitions, and RL research. AI input automatically disables if an online lobby or match is detected.

---

## How to Install & Play (5 Simple Steps)

Requires **Windows 10/11 (64-bit)** and a Steam copy of *Nidhogg*.

1. **Install Python (if you don't have it):**
   Download **Python 3.11 or 3.12 (64-bit)** from [python.org/downloads](https://www.python.org/downloads/) and **check "Add Python to PATH"** during installation.
2. **Download NidhoggAI:**
   Click the green **`<> Code`** button at the top of this page → **Download ZIP**, then unzip it anywhere (e.g., Desktop or Downloads).
3. **Run 1-Click Setup:**
   Double-click **`SETUP_FOR_GAMERS.bat`** inside the unzipped folder. *(Installs lightweight CPU PyTorch and reads map layouts from your local Steam Nidhogg install.)*
4. **Download the AI Checkpoints from [Releases](https://github.com/AlduinsDoom/NidhoggAI/releases/latest):**
   - **To get the full peak Human-Limited AI (`[1]`) working on all 5 maps**, download **all 5** of these files and drop them into the **`checkpoints\`** folder:
     - `nidhogg_castle_v3_nash.pt`
     - `nidhogg_mines_v3_nash.pt`
     - `nidhogg_clouds_v3_nash.pt`
     - `nidhogg_wilds_v3_nash.pt`
     - `nidhogg_cemetery_v3_nash_ema.pt`
   - *(Optional)* To play earlier/easier training milestones (`[2]`–`[8]`), download any of `nidhogg_castle_u01000.pt` through `nidhogg_castle_v2_final.pt` into **`checkpoints\`**.
   - *(Coming Soon)* **Unrestricted `60 Hz / 0 ms` God AI (`[G]`)** checkpoints are currently training and will be released in a future update (they will go into **`checkpoints\unrestricted\`**).
5. **Play!**
   - Open Steam *Nidhogg* and start a **Local** or **Singleplayer / Arcade** match on any map.
   - Double-click **`PLAY_NIDHOGG_AI.bat`**, press **`1`** (or `2`–`8`), choose **`[1] Player 1`** or **`[2] Player 2`** *(automatically reads your Steam Nidhogg keybinds — no rebinding required!)*, then **click back into the Nidhogg window**.

### Controls & Hotkeys
- **AI Keys:** Uses standard Steam *Nidhogg* controls automatically — **Player 1:** `WASD + F (Attack) + G (Jump)`, **Player 2:** `Arrow Keys + M (Attack) + N (Jump)` (and auto-reads custom `bindingsPlayer1/2.json` if you rebound them in-game). No rebinding needed!
- **`F8`** — Swap which side the AI controls (Yellow ↔ Orange). *(Also auto-detects within ~0.4s.)*
- **`F9`** — Pause / Resume AI.
- **`F10`** — Quit cleanly and release all keys.

---

## How Good Are the AIs? (Are They Beatable by Humans?)

- **Progression Checkpoints (`[2]`–`[8]`, `u1,000 → u13,400`):** Scale smoothly from basic sword drills up to strong tournament-level play — great for warming up or matching your skill level.
- **Peak Human-Limited AI (`[1]` — Currently Released):** Trained for `79B+` frames against cumulative neural exploiters while strictly obeying authentic elite human limits (`183–233 ms` visual delay, `320×200` viewport, fair tall-grass visibility, finger cooldowns, and timing jitter). It reads habits mid-match and punishes repeated patterns rapidly. **Is it beatable?** Against casual and intermediate players it feels overwhelming; **strong veteran humans *can* still steal occasional games** through unpredictable mixups because it has real human reaction limits, though beating it consistently over a set is very tough.
- **Unrestricted God AI (`[G]` — Coming Soon):** Trained from scratch at true `60 Hz` with `0 ms` reaction delay, zero jitter, and full visibility — designed to be effectively **unbeatable by humans**.

| Menu Key | Checkpoint File(s) | Folder | Status |
|---|---|---|---|
| **`[2]`–`[8]`** | `nidhogg_castle_u01000.pt` → `nidhogg_castle_v2_final.pt` | `checkpoints\` | Released (`v1.0.0`) |
| **`[1]`** | All 5 `*_v3_nash*.pt` files listed in Step 4 (auto-routed by map) | `checkpoints\` | Released (`v1.0.0`) |
| **`[G]`** | All 5 `*_god_nash*.pt` files (`60 Hz / 0 ms`, auto-routed by map) | `checkpoints\unrestricted\` | **Coming Soon** |

---

## Hardware Compatibility

- **Playing Live (`PLAY_NIDHOGG_AI.bat`):** Works on **any Windows 10/11 64-bit (x64) PC or laptop** — Intel, AMD, NVIDIA, or integrated graphics. Runs on CPU by default (`~1.4 ms/step`, `~690 Hz`, `0` VRAM, no C++ compiler needed). *(macOS, Linux, and Windows ARM64 are not supported for the live Windows Steam bridge, which targets the 64-bit Windows Steam `Nidhogg.exe` build.)*
- **Headless Simulator & Training (`FastNidhoggSim`):**
  - **C++17 CPU Sim (`OpenMP`):** Windows, Linux, and macOS (including Apple Silicon M1–M4) — requires a C++17 compiler.
  - **CUDA GPU Sim:** NVIDIA GPUs (`CC 8.0+`: RTX 30/40/50 series, A100, H100, Blackwell) with CUDA Toolkit (`nvcc`).

---

## For Developers: `FastNidhoggSim` (C++17 / CUDA Simulator)

Single-source-of-truth `__host__ __device__` physics engine covering all **42 rooms across all 5 official maps** (Castle, Mines, Clouds, Wilds, Cemetery), auto-compiled on first import:

- **Speed:**
  - **NVIDIA RTX PRO 6000 Blackwell (`188 SMs`):** **`157.9M FPS`** (`skip=1`, `bf16`) / **`177.1M FPS`** (`skip=4`, `2.95M×` real-time).
  - **NVIDIA H100 80GB (`132 SMs`):** **`1.99M–2.79M totFPS`** full 2-layer GRU PPO + R-NaD training (`PackedSequence` BPTT + native `CUDAGraph` rollouts + `torch.compile` + `bf16`).
  - **48-Core CPU (`OpenMP`):** **`10.62M FPS`**.
- **Parity & Mechanics:**
  - Verified **100% CPU == CUDA bit-exact parity** (`24/24` pytest suite) and live `ReadProcessMemory` replay parity against Steam `Nidhogg.exe`.
  - Full collision masks, slopes, ledges, pits, sword clashes/disarms/throws, divekicks, room transitions, conveyors & smooshers (Mines), dissolving clouds & defensive blocks (Clouds), tall-grass occlusion & hollow logs (Wilds), and dark doorways/grass (Cemetery).
  - Toggleable elite human neuro-motor limits (`HumanLimitsConfig` vs `HumanLimitsConfig.raw_parity()`).

```bash
pip install -e .
python scripts/extract_from_steam.py       # Extracts Castle geometry locally from Steam data.win
python scripts/extract_all_maps.py         # Extracts all 5 maps (42 rooms) locally
pytest -q                                  # Run 24/24 physics, parity & multi-map tests
python scripts/benchmark_sim.py            # Benchmark CPU & CUDA FPS

# Train from scratch (Castle) or transfer-train another map
python -m nidhogg.rl.train --map castle --arch-version 2 --num-envs 16384 --updates 10000 --compile
python -m nidhogg.rl.train_map --map mines --init-from checkpoints/nidhogg_castle_v3_nash.pt --arch-version 2 --compile

# Neural exploiter hunt & R-NaD + PFSP Nash hardening
python -m nidhogg.rl.exploiter --mode hunt --map castle --target checkpoints/nidhogg_castle_u10000.pt --out checkpoints/exploiter_r1.pt --compile
python -m nidhogg.rl.exploiter --mode harden --map castle --resume checkpoints/nidhogg_castle_u10000.pt --exploiters checkpoints/exploiter_r1.pt --pfsp-exploiters --rnad-eta 0.025 --compile
```

---

## License & IP

- **GPLv3** — see [LICENSE](LICENSE).
- **Zero game assets distributed:** No *Nidhogg* executables, `data.win`, sprites, audio, or extracted level headers are included. Map geometry is extracted locally from your own legally owned Steam installation (`castle_assets.cuh` and `all_maps_assets.cuh` are gitignored).
