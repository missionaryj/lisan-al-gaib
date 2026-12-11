# lisan al gaib

An AMD-focused build of [larp-amd](https://github.com/iceboerg00/larp-amd), the
compatibility layer that runs an Xbox Series title natively on Windows from
files the user supplies. It is tuned for the **Ryzen 7000 (Zen 4)** processors
and **Radeon RX 7000 (RDNA 3)** graphics cards.

**This repository contains no game files, code or assets.** You need your own
copy of the game. It is not affiliated with or endorsed by the game's
developer or publisher, or by AMD.

Other hardware still runs: NVIDIA and Intel paths from upstream are kept, so
upstream fixes keep merging cleanly. Every default and every optimization here
targets the reference machine:

| | Reference machine |
|---|---|
| CPU | Ryzen 7 7700X (8 cores, 16 threads, one CCD) |
| GPU | Radeon RX 7700 XT, 12 GB |
| RAM | 32 GB DDR5-6000 |
| Display | 1920x1080, FSR upscaling and FSR frame generation |

---

## What's different from larp-amd

Based on larp-amd 4.6.1 (merged 11 December 2026: FSR frame generation flicker,
the tile-mapping race, XeSS frame generation, saves, AZERTY, ultrawide output and
the RX 9000 compiler-crash fixes), on top of 4.5.1 and its 4.5.2 hotfix
([larp-amd#448](https://github.com/iceboerg00/larp-amd/pull/448)). Where lisan al
gaib chose otherwise it keeps its own default: one pipeline worker per logical
processor instead of 4.6's eight on AMD, every pixel program in the safer form on
AMD instead of the five-program list, and `LARP_AMD_WIDEN`'s listed programs.

| Change | Effect on the reference machine | Status |
|---|---|---|
| Recording threads and the layer's frame threads raised to the title's task-worker priority | Gameplay average 34.2 → 37.8 fps, median frame 28.3 → 24.9 ms, frames over 33 ms 21% → 14% | Here; also sent upstream as [larp-amd#248](https://github.com/iceboerg00/larp-amd/pull/248) |
| Heap dedup: of the ~12 MB the title re-announces each frame, only changed 4 KiB pages go up, compared outside the feed lock (opt-in `RUST_HEAP_DEDUP=1`) | Removes the feed-lock contention seen in kernel profiles | Here; part of larp-amd#248 |
| Frame-time log (`RUST_FRAME_TIMES=<csv>`), `frametimes_summary.py`, `profile_sampler.ps1` | Measuring tools | Here; part of larp-amd#248 |
| Frame generation presented by the pacer alone; 3 swap-chain buffers (`LARP_SWAP_BUFFERS` 2–4); a frame-generation line in release logs | Even pacing with FSR frame gen 2x: median 15.8 ms between shown pictures, none under 8 or over 25 ms; the title's present no longer waits on ours | Here; also sent upstream as [larp-amd#384](https://github.com/iceboerg00/larp-amd/pull/384) |
| Crash-safe pixel shaders (no "live quads") for every affected shader by default on AMD (`LARP_NO_LIVE_QUADS`; `list` gives upstream's three-shader default) | Against the RDNA GPU page-fault device removals (`0x887A0006`, larp-amd issue 253); compiles no slower on an RX 7700 XT | Here |
| Shader pipeline compiling on every logical processor by default, at most one worker per 2 GB of RAM (`LARP_PRELOAD_THREADS`) | First compilation about 16 min instead of about 26 on the 7700X | Here |
| `zen4` build profile and `tools/build-zen4.ps1`: fat LTO, one codegen unit, `target-cpu=znver4` | No measurable change in gameplay (37.1 → 37.5 fps, within run-to-run noise): the game is GPU-bound on this machine. For Ryzen 7000 and newer only (needs AVX-512); the plain release build runs everywhere | Here |
| Render-target pool shared on 12 GB cards too (`LARP_ALIAS_SHARE`; upstream shares only under 10 GB); memory line and copy-back counts in release logs (`LARP_MEM_LINE`, `LARP_COPYBACK_STATS`) | 0.4 GB less on the card at the same frame rate (37.8 against 37.8 fps), under the layer's memory target in game, so it keeps mip textures instead of dropping them | Here |
| Card memory: compute pipelines no earlier run dispatched released (`LARP_KEEP_COMPUTE`), occlusion query heaps shared between lists instead of kept by each, smaller texture heaps (16 MB, `LARP_TEX_BLOCK_MB`) and buffer heaps (64 MB); a video memory tracer (`LARP_VRAM_TRACE`) | In game 9.5–9.7 GB → 8.9–9.2 GB on the card at the same frame rate (35.4 against 35.7 fps): compute pipelines 471 → 255 MB, query heaps 171 → 1 MB, less free space held in heaps | Here |
| Card buffers of 64–512 KiB (the copies of title memory) placed in zeroed heaps of CPU-writable card memory instead of committed (`LARP_ZEROED_HEAPS`): the driver gives a committed one of 64–256 KiB 256 KiB | The driver's own card memory about 2.3 → 1.1 GB; in game 7.6 GB on the card besides the kept-mip cache, against about 9.6 before this day's memory work; same frame rate (39.9 against 38.3 fps, two benches each) | Here |
| Buffer heaps: ray tracing's short-lived buffers in card heaps of their own (`LARP_CARD_SPLIT`), 16 MB zeroed heaps (`LARP_ZEROED_HEAP_MB`), an idle spare heap released after 5 s (`LARP_HEAP_SPARE_SECS`); free space by heap kind in the memory line; the video memory tracer counts FidelityFX contexts destroyed | Free space in the card's buffer heaps about 300 → 150–250 MB, most of what is left taken at busy moments; same frame rate (39.5 against 39.5 fps, two benches each). The FidelityFX contexts held 180 MB, not twice that after an upscaler change: the tracer counted their making and not their release | Here |
| Kept mip levels capped at 256 MB by default (`LARP_KEPT_MIPS_MB`, `off` for upstream's fill to the layer's memory target) | In a 50-minute session 8.0 GB on the card on average against 8.8 uncapped; frames over 100 ms 0.9 a minute against 3.6 and 1% low 21.1 against 13.9 fps; the median frame 0.9 ms longer | Here |
| Streamed textures' mip-level changes get their host textures made ahead on a thread of their own (`LARP_TEX_AHEAD`); the frame-time log also writes each frame's layer costs and its time in each stage of the submit path; a log line for a slow texture stage | Hitches when zooming, turning and shooting: frames over 40 ms 97 → 4, over 100 ms 7 → 0, no slow texture stage in play (a short drive; the submissions made up to 3,940 textures, 18 to 480 ms, before) | Here |
| Shader translation on AMD: the heaviest compute shader, `39f0e9aeb156a61c`, has its per-lane branches before a descriptor read once for the wave taken by the whole wave, as on NVIDIA, instead of a non-uniform descriptor (`LARP_AMD_WIDEN`, a list by program; larp-amd turns this off on AMD after an RX 9070 XT crash in another shader). The shader cache keys it per program, so a change translates only those again | That shader 1.2 → 0.74 ms a frame (two benches each, the card's time by program); Radeon GPU Analyzer: per-lane branches 6,281 → 28, scratch memory reads and writes halved. The frame rate moves within run-to-run noise | Here |
| Shader translation on RX 7000: the console's 16-bit float arithmetic runs as the card's own 16-bit operations by default (`LARP_NATIVE_F16`, opt-in before), in place of f32 math rounded to f16 in about 20 instructions each; checked bit for bit on an RX 7700 XT | The heaviest draw of a frame (pixel `4a399c417a239bc8`, 58 f16 operations): 38% less pixel code (Radeon GPU Analyzer). In game that draw took 0.2–1.8 ms a frame against 2.3–4.4 before, partly by the scene. Benches on: 37.4 and 32.8 fps (the second right after the shaders were translated again); off, the same day: 31.6–34.5. Scenes differ from run to run, so the frame rate alone cannot settle a change this size | Here |
| Shader translation fixes from larp-amd: loops leave through their own exit at the iteration limit (#911); branch tables, vectorized loads, a probed native-half rounding check and a one-compare legacy multiply (#833); every ray loop stops after 4,095 steps (#873). #873's clamp on the ray-traced lighting dispatches is off by default (`LARP_RT_GUARD=1` turns it on): on the RX 7700 XT it made the whole picture flicker | No flicker with the clamp off (checked in game 9 December 2026); not benched on their own | Here; from larp-amd#911, #833, #873 |
| Shader translation: `LARP_FAST_LEGACY_MUL=guarded` multiplies the console's legacy multiplies plainly except where an operand comes from a division (a reciprocal among them), exp, log, square root or reciprocal square root, which can make an infinity or NaN from finite inputs (on by default; `LARP_FAST_LEGACY_MUL=0` for the exact form) | Vice City at ~7,000 draws, 3 runs each: card time in the programs measured 11.7% lower (card busy 18.3 → 16.9 ms a frame), fps no higher at that spot (45.1 guarded vs 46.1 exact, within the run-to-run noise; the card already waits ~5 ms a frame there); hot shaders 14–17% smaller; no crash. No black or white specks seen in game (9 December 2026) | Here |
| Once-a-frame pass over the view heap's buffer views that shaders pick by index: the copies it refreshes kept from pass to pass instead of listed anew, the watched ranges kept in order so a change finds the ones it meets without testing all ~90,000, the ~6,400 refreshes asked under one lock; a per-copy map that skipped nothing removed. The fed heap counts its writes after letting go of its lock | The pass takes ~1.25 ms a frame instead of ~3–6 ms on the recording thread that runs it. Vice City, 3 runs each against the build before: 46.9 against 45.6 fps average, median frame 21.1 against 21.9 ms, 1% low 41.3 against 41.1 | Here |
| The swap chain at the output size chosen in the settings, or held to the monitor's size (`LARP_PRESENT_CAP`): before, the title's 4K interface plane made it 3840x2160 on a 1080p screen | Card busy 17.6 → 17.1 ms a frame at 1080p with FSR frame generation, fps unchanged within noise; less card memory; tearing allowed again | Here; from larpcity/larp 3bde102 (yyc160) and b274006 (ZerefDragnee1l) |
| The fed graphics heap written by the CPU straight into card memory, in a GPU upload heap (`LARP_FED_GPU_UPLOAD`), the copy queue's fence signalled right after a submission's uploads (larp-amd#1161), barriers coalesced before their access masks are cleaned, title root views volatile; streamed geometry whole only on 16 GB cards and up (`LARP_GEOMETRY_WHOLE`, so not here) | Dense Vice City, about 8,000 draws: the card's wait on the copy queue 4.8 → 1.9 ms a frame, fps at matching draw counts up 0.3–1.4 (one 4-minute run each); 0 fed-heap copies left on the copy queue | Here; from larp-amd#832 by oopsmishap |
| Crash fixes from larp-amd 4.6.1: the graphics queue goes behind the copies sent so far before it maps or unmaps tiles of streamed geometry (a race the debug layer flags, then page faults; `LARP_TILES_AFTER_COPIES=0` leaves it out); heap indices read once for the wave on every AMD card, not only RX 6000 (an RDNA 3 device removal in a police fight); a descriptor reference retired before its slot is reused; the local placement budget reserved atomically. The card left idle before FSR frame generation's context is made at the first frame in the world (`LARP_FG_MAKE_IDLE`), and that creation guarded: about 1 start in 6 hung the card there (`0x887A0006`, no page fault) and the process ended inside FidelityFX with no report; none in 20 starts since, though why the wait helps is not known. `LARP_D3D12_DRED=pagefault` keeps device-removed data without the breadcrumbs that hid it; the pipeline-creation SEH guard from larp-amd pull request 584. The first start translates and compiles the shaders again (about 25 minutes at the menu on the 7700X) | Same frame rate (39.8 against 39.9 fps, 4 runs each). Device removals at world entry: 3 on the build before in one day (one in these benches), none in 5 starts with the fixes | Here; from larp-amd be97eb5 (issue 698), b5dd532 (issue 247), pull requests 726 and 727 |
| The `mods\` loader leaves the `.asi` files in a folder with a plugin host (`ViceHook.dll`) to that host, and loads them itself only if the host fails to load | ViceHook and its plugins work as their authors intend: in game, the VI:MP multiplayer client loaded through ViceHook, joined a local server and showed two bots (10 December 2026) | Here; from larpcity/larp (`apps/larp/src/mods.rs`, with its tests) |

Planned, in rough order. Nothing below is done yet:

- A profile-guided (PGO) Zen 4 build.
- Less layer work on the title's render-phase thread (`subrender::run_phases`): in a dense scene ~94% of its running time is the layer and the driver (barrier groups, fed-heap announcements, title memory reads, list resets). The card's idle gaps (~7 ms a frame, mostly submission boundaries) were measured and are not what sets the frame: the title never waits for the card.
- Cheaper translated shaders on AMD: several heavy compute shaders still need the most registers the card has and spill to memory (`87df99711607dd60` among them, 0.7 ms a frame), where the console's need far fewer. Measured 9 December 2026 against the console's own code with RGA: AMD's compiler fully unrolls small constant-count loops whatever the shader asks (one compute shader goes from 465 console instructions to 27,592), and every legacy multiply costs four instructions where the console has one (RDNA 3's `v_mul_dx9_zero_f32` cannot be reached from DXIL). Removing the 2 GiB offset clamps from heap views made the code 3–5% smaller but the card no faster.

---

## Using it

Use it exactly like larp: you need the full runtime folder (`configure.cmd`,
`series-s.cmd`, `series-x.cmd`, `bin\dlss\`, `bin\fsr\`, `bin\shader-replace\`).
Build `larp.exe` from this repository and replace `bin\larp.exe` with it. The
guides in [`docs/`](docs/) still describe larp; everything in them applies.

## Building from source

Requirements: Windows 10/11 x64, Rust (the version in `rust-toolchain.toml`),
Visual Studio 2022 C++ Build Tools, and the Windows 10/11 SDK (`dxc.exe`).

```powershell
cargo build --release -p larp
# then copy target\release\larp.exe into your runtime folder's bin\
```

For Ryzen 7000 (Zen 4) and newer, the tuned build (it does not start on
processors without AVX-512):

```powershell
.\tools\build-zen4.ps1
# then copy target\x86_64-pc-windows-msvc\zen4\larp.exe into bin\
```

## Reporting bugs

Run `larp.exe zip-logs` (it strips your Windows user name) and attach the zip
with your CPU, GPU, driver version and RAM to an issue in this repository.

---

## Credits and license

This project stands on the work of these projects and their contributors:

- **CNF** (`larp` commit `1c2a608`, `GPL-3.0-or-later`): the original larp.
- **[VIctory](https://github.com/Marvisak/VIctory)** by Marvisak and contributors (`GPL-3.0-or-later`): the layer larp was made from.
- **[larp community fork](https://github.com/larpcity/larp)** and its contributors (`GPL-3.0-or-later`).
- **[larp-amd](https://github.com/iceboerg00/larp-amd)** by iceboerg00, Bov3rs and contributors (`GPL-3.0-or-later`): the base of this repository, with its AMD RDNA fixes.
- **[Darner](https://github.com/tyr0nsur/Darner)** by tyr0nsur and contributors (`GPL-3.0-or-later`): DualSense HID, button prompts, HDR10, exposure, AMD `amdxc64` fixes, phone audio, direct mouse camera and Z-ROX controller hold, through larp.
- **XCL** by ivall and contributors (`GPL-2.0-only`): a behavioral reference only. No XCL code is in this repository, as GPL-2.0-only code cannot be combined with GPL-3.0 code.

Works with, no code included: **[ViceHook](https://github.com/ACDevkit/vicehook)** by Ethan Aldrich, `larp-support` branch by ACDevkit (MIT), the plugin host the `mods\` loader hands `.asi` files to, and **[VI:MP](https://github.com/bcortezf/VI-MP)** by bcortezf and contributors (MIT), the multiplayer mode tested with it.

Code is only taken from projects whose license allows it in a
`GPL-3.0-or-later` work. Projects under GPL-2.0-only, or with no license, are
studied for behavior and never copied.

Licensed under **GPL-3.0-or-later**. See [LICENSE](LICENSE).
