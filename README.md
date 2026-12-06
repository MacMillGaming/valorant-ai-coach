# Valorant AI Coach — Hybrid Two-Engine Multimodal VOD Analyzer (v1)

An offline, post-match AI tactical coach for **VALORANT** that scans full 30–45 minute gameplay recordings locally on a consumer GPU (`~0.25 GB` VRAM) to isolate exact win-probability collapses, then delivers video-and-audio-grounded coaching critiques at **~$0.15–$0.25 per match**.

> **Demo Video:** *[Link to 90-second showcase video]*<br>
> **Live Interactive Demo:** [Try the v1 Replay (Bind & Ascent)](https://macmillgaming.github.io/valorant-ai-coach/)<br>
> **v2 Closed Alpha Waitlist:** *TBD*<br>
> **Source Availability:** Core telemetry extractors, prompt pipelines, model weights, and proprietary datasets are kept private for upcoming v2 commercialization. Live technical walkthroughs of the private codebase are available upon request for engineering interviews.

---

## Dashboard Preview

### Local 35M World Model Win-Probability Curve & Telemetry Inspector
*Ascent / Sova full-match scan showing real-time win-probability curves $V(s_t)$, counterfactual recovery markers, annotated blunder sub-clips, and the live `$0.1875` match API cost ledger (`6` calls at `thinking=medium`).*

![Valorant AI Coach Dashboard — 35M World Model Win-Probability Curve and Telemetry Inspector](assets/dashboard_overview.jpg)

### Grounded Multimodal Blunder Report & High-Impact Play Recognition
*`2,214` active 4 Hz combat steps distilled into `5` verified preventable blunders, `1` credited High-Impact Play (`213`-damage 0-armor Classic eco), and `0` false positives—grounded in 1080p HUD states, Regen Shields, cooldowns, and team voice comms.*

![Valorant AI Coach Grounded Multimodal Blunder Report](assets/tactical_report.png)

---

## Why a Two-Engine Architecture?

Sending a 40-minute 1080p match straight to a cloud multimodal LLM is slow, expensive, and noisy. Conversely, pure scoreboard stat trackers miss positioning, voice comms, utility cancels, and crossfires.

**Valorant AI Coach** splits the problem into two specialized stages:

```mermaid
flowchart LR
    A[Raw 1080p VOD / Unlisted YT] --> B[Engine A: Local CUDA ~0.25 GB VRAM]
    subgraph B[Engine A: Local Event Localization]
        B1[4 Hz Multi-Head HUDNet 0.83M + CV Guards] --> B2[TemporalConv IDM Action Recovery]
        B2 --> B3[32.28M Causal World & Value Transformer]
        B3 --> B4[Counterfactual Rollout & Blunder Filter]
    end
    B4 -->|Top 5-8 High-Signal Windows| C[Engine B: Multimodal Tactical Coach]
    subgraph C[Engine B: Grounded Critique & Verification]
        C1[1080p Pre/Post Sheets + Macro Storyboard + 7s 3 FPS Video/Audio]
        C1 --> C2[3-Way Verdict Gate: Blunder / High-Impact / False Positive]
    end
    C2 --> D[Interactive Dashboard + Win-Prob Curve + Cost Ledger]
```

### Engine A — Local CUDA Telemetry & Value Estimation (`~0.25 GB` Resident VRAM)
* **Hybrid Multi-Head `HUDNet` (`0.83M` params, `~37 MB` VRAM):** Strided at 4 Hz alongside deterministic OpenCV safety gates to classify round phase (`ALIVE_POV`, `BUY_PHASE`, `DEAD_SPECTATING`, `POST_ROUND`), 5v5 alive counts, ability readiness, and vision impairments (`CLEAR`, `FLASHED`, `NEARSIGHTED`).
* **Inverse Dynamics Model (`TemporalConvIDM`):** Recovers player movement and gunfire actions (`a_t`) from raw VODs without requiring live game hooks or memory reads.
* **Causal World & Value Transformer (`32.28M` params):** An 8-layer (`d_model=512`, `n_heads=8`) transformer trained on 4 Hz state-action trajectories to predict round win probability $V(s_t)$ and evaluate 3-branch counterfactual rollouts.
* **Zero In-Game Interference:** Strictly an offline post-match video analyzer—no game memory reading, no DLL injection, and no live overlays.

### Engine B — Round-Aware Multimodal Tactical Coach
* **Targeted High-Context Inspection:** Receives only verified combat windows packaged with native 1080p pre/post HUD & killfeed crops, a 6-frame macro round storyboard (`-26s` to `+38s`), and a 7.0s 3 FPS clip with native game audio and team voice comms.
* **3-Way Verdict Gate:** Classifies every surfaced play as a preventable **`BLUNDER`**, a credited **`HIGH_IMPACT_PLAY`** (e.g., winning a `2K` site hold, sticking a `28 HP` defuse, or dealing `213` damage on a 0-armor eco), or a filtered **`FALSE_POSITIVE`**.
* **Offline Local Fallback:** Includes a lazy-loaded `Qwen3-1.7B` 4-bit NF4 QLoRA + RPO-DPO fallback mode (`$0.00` API cost).

---

## Verified v1 Engineering Benchmarks

All validation matches were manually audited frame-by-frame (video + native audio) against Engine B critiques on a single RTX 3060 6GB laptop GPU.

### Cross-Map & Cross-Agent Generalization (`v1`)

| Match Benchmark | Active 4 Hz Steps | Verified Blunders | High-Impact Plays Credited | False Positives | Spectator Leaks | API Signal Efficiency | Match API Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bind — Skye** *(Multi-match OBS VOD)* | `2,589` | **`5 / 5`** | `2` (`28 HP` defuse, `2K` hold) | `1` *(Halftime Buy Menu)* | **`0`** | `87.5%` (`7/8`) | `~$0.25` (`medium`) |
| **Sunset — Sova** *(Unseen Map/Agent)* | `1,557` | **`5 / 5`** | `0` | **`0`** | **`0`** | **`100.0%`** (`5/5`) | **`$0.1531`** (`medium`) |
| **Ascent — Sova** *(Unseen Map)* | `2,214` | **`5 / 5`** | `1` (`213`-dmg Classic eco) | **`0`** | **`0`** | **`100.0%`** (`6/6`) | **`$0.1875`** (`medium`) |
| **Haven — Sova** *(Unseen Map)* | `3,039` | **`5 / 5`** | `1` (`0`-armor eco pick) | **`0`** | **`0`** | **`100.0%`** (`6/6`) | `$0.3183` (`high`) |

* **Key Cost Finding:** Running at `thinking=medium` matched `thinking=high` at **9.5–10/10 grounded accuracy** while cutting API spend by ~45–50% (`~$0.03/clip`).
* **Single-Match Guard:** Automatically detects end-of-match boundaries inside multi-match OBS recordings, terminating scans cleanly and avoiding wasted inference on subsequent matches.

### v1 Stabilization Progression (Bind Benchmark)

| Metric | Early v1 | Mid v1 | Final v1 | Net Improvement |
| :--- | :---: | :---: | :---: | :---: |
| **Active 4 Hz Combat Steps Recovered** | `1,066` | `1,927` | **`2,589`** | **+142.9%** (eliminated dropped rounds) |
| **Verified Blunders Surfaced** | `2` | `2` | **`5 / 5`** | Full 5-clip match coverage |
| **False Positives Sent to Cloud Coach** | `5` | `10–11` | **`1`** | **-91%** wasted API calls from peak |
| **API Signal Efficiency** | `37.5%` | `21.4%–23.1%` | **`87.5%`** | **+50.0 pts** (`100%` on unseen maps) |
| **Spectator Cam Leaks** | `0` | `0` | **`0`** | Held at **0%** across all runs |

---

## Key Technical Problems Solved in v1

1. **Eliminating False Death & Buy-Phase Latches via 4 Hz Temporal Debouncing:** Raw single-frame HUD classification flickered during ability POV switches (Trailblazer/Owl Drone) and Viper's Pit fog, causing false round lockouts. Adding `0.60s` (`12`-slice) confirmation latches paired with deterministic `COMBAT REPORT` / `SWITCH PLAYER` checks eliminated spectator leaks and recovered +142.9% active combat frames.
2. **Separating POV vs. Ally Minimap Masks:** Early contour detection allowed larger teammate icons to displace the POV coordinates, triggering bogus `ISOLATED_SOLO` flags. Splitting yellow POV-arrow extraction from cyan ally masks fixed tradeable-spacing telemetry across active site executes.
3. **De-Anchoring Multimodal Reasoning from Noisy Telemetry:** Passing Engine A `ΔV` and spacing tags as *unverified hints* rather than hard ground truth—paired with 1080p Killfeed/Combat Report sheets—stopped agent-identity swaps, caught mid-clip ability cancels, and grounded critiques directly in team voice comms.

---

## Product Roadmap

* **v1 — Prototype (Complete):** End-to-end Two-Engine pipeline proven across Bind, Sunset, Ascent, and Haven with 9.5–10/10 grounded accuracy at ~$0.15–$0.25/match.
* **v2 — Closed Alpha & Scaled Telemetry (In Progress):** Expand `HUDNet` training corpus across enemy outline colors, Regen Shields, and resolutions (`>95%` round-phase accuracy); add Half-1/Half-2 side-consistency guards; launch invite-gated Unlisted YouTube intake with 1-click tester feedback and clean-room hard-negative harvesting.
* **v3 — Local Proprietary VLM Integration:** Fine-tune an open-weight multimodal VLM on clean-room v2 video + telemetry data to replace or supplement cloud inference for low-cost, scalable coaching.

---

*Valorant AI Coach isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone officially involved in producing or managing Riot Games properties. Riot Games, and all associated properties are trademarks or registered trademarks of Riot Games, Inc.*
