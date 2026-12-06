#!/usr/bin/env python3
r"""
Module 4: 35M Causal World & Value Transformer + Counterfactual Rollout Simulator (Engine A - Stage 3)
Target Environment: PC #2 (RTX 3060 6GB | CUDA FP16 Mixed Precision)

Exact Checkpoint-Locked Architecture (32,279,478 parameters | 157/157 state_dict tensors):
- Pre-Training (`--mode pretrain`): Trains all heads (next_state, value, mouse, WASD move, buttons)
  on shards in `data/shards_npy/` (all shards by default, or pure Phase-3 + GT with `--phase3-only`,
  and optionally `--from-scratch`) with action-conditioning dropout. Swiftplay shards (`*swift*`)
  are automatically excluded so IDM-only GT recordings never pollute Engine A.
- Fine-Tuning (`--mode finetune`): Low-LR (`5e-5`) calibration pass. Pass `--phase3-only` to calibrate
  across ALL clean Phase-3 + GT shards in `data/shards_npy/`, or omit it to fine-tune strictly on
  shards with local backing video in `data/raw_vods/`.
- Simulation (`--mode simulate`): Evaluates VODs with real backing video in `data/raw_vods/`
  (resolving both `gt_*` and split `yt_*_{atk,def}_full_*` shards to their backing `.mkv`/`.mp4`,
  excluding `*swift*` shards) and uses FFmpeg frame-accurate slicing (6.5s window: 4.8s pre + 1.7s post
  on fatal deaths; 4.2s pre + 2.3s post on non-fatal duels) for browser-ready H.264 720p60 dashboard clips.
- High-ELO Tactical Tempo, Vision-Impairment & Animation-Lock Gate: Distinguishes slow early-round
  default clearing (`Sova_C_Owl_Drone_Clear`) from late-round time crunches (`<=28s`), man-advantage
  passive crossfires (`4v3`), tight ally trade windows (`dist <= 0.14`), sudden mechanical snap duels,
  and flash/nearsight-impaired engagements (`FULL_FLASH_BLIND` / `NEARSIGHTED_BLIND`).
"""

import argparse
import glob
import json
import math
import os
import random
import subprocess
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    import imageio_ffmpeg
    FFMPEG_EXE: Optional[str] = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    FFMPEG_EXE = None

# ==============================================================================
# LOCKED ARCHITECTURAL & SIMULATION CONSTANTS
# ==============================================================================
STATE_DIM: int = 32
ACTION_DIM: int = 10
ACTION_COND_DIM: int = 21  # 2 (dx, dy) + 9 (one-hot WASD move_dir 0..8) + 10 (raw action channels)

VISION_CLEAR: int = 0
VISION_FLASHED: int = 1
VISION_NEARSIGHTED: int = 2

D_MODEL: int = 512
N_LAYERS: int = 8
N_HEADS: int = 8
D_FF_SWIGLU: int = 1792
MAX_SEQ_LEN: int = 400
DROPOUT_RATE: float = 0.10

NUM_MAPS_RESERVE: int = 16
NUM_AGENTS_RESERVE: int = 40

ROLLOUT_HORIZON_STEPS: int = 3
ROLLOUT_HORIZON: int = 3
BLUNDER_DELTA_V_THRESHOLD: float = -0.15

MAP_ID_TO_NAME: Dict[int, str] = {
    0: "Ascent",
    1: "Haven",
    2: "Bind",
    3: "Split",
    4: "Lotus",
    5: "Sunset",
    6: "Icebox",
    7: "Breeze",
    8: "Fracture",
    9: "Pearl",
    10: "Abyss",
}

AGENT_ID_TO_NAME: Dict[int, str] = {
    0: "Jett",
    1: "Omen",
    2: "Sova",
    3: "Killjoy",
    4: "KAY/O",
    5: "Raze",
    6: "Cypher",
    7: "Viper",
    8: "Chamber",
    9: "Clove",
    10: "Iso",
    11: "Reyna",
    12: "Gekko",
    13: "Fade",
    14: "Breach",
    15: "Skye",
    16: "Astra",
    17: "Brimstone",
    18: "Phoenix",
    19: "Yoru",
    20: "Neon",
    21: "Harbor",
    22: "Deadlock",
    23: "Vyse",
    24: "Sage",
    25: "Tejo",
    26: "Waylay",
    27: "Veto",
    28: "Miks",
}

AGENT_ABILITY_CATALOG: Dict[str, Tuple[str, str, str, str]] = {
    "Jett": (
        "Jett_C_Cloudburst_Smoke",
        "Jett_Q_Updraft",
        "Jett_E_Tailwind_Dash",
        "Jett_X_Blade_Storm",
    ),
    "Omen": (
        "Omen_C_Shrouded_Step_Reposition",
        "Omen_Q_Paranoia_Blind_Swing",
        "Omen_E_Dark_Cover_OneWay_Smoke",
        "Omen_X_From_The_Shadows",
    ),
    "Sova": (
        "Sova_C_Owl_Drone_Clear",
        "Sova_Q_Shock_Bolt_Chip",
        "Sova_E_Recon_Bolt_Info_Check",
        "Sova_X_Hunters_Fury",
    ),
    "Killjoy": (
        "Killjoy_C_Nanoswarm_Molly",
        "Killjoy_Q_Alarmbot_Hold",
        "Killjoy_E_Turret_Crossfire",
        "Killjoy_X_Lockdown",
    ),
    "KAY/O": (
        "KAYO_C_FRAG_ment_Molly",
        "KAYO_Q_FLASH_drive_Popflash",
        "KAYO_E_ZERO_point_Suppress_Knife",
        "KAYO_X_NULL_cmd",
    ),
    "Raze": (
        "Raze_C_Boom_Bot_Clear",
        "Raze_Q_Blast_Pack_Satchel",
        "Raze_E_Paint_Shells_Nade",
        "Raze_X_Showstopper",
    ),
    "Cypher": (
        "Cypher_C_Trapwire_Crossfire",
        "Cypher_Q_Cyber_Cage_Activation",
        "Cypher_E_Spycam_Info_Tag",
        "Cypher_X_Neural_Theft",
    ),
    "Viper": (
        "Viper_C_Snake_Bite_Molly",
        "Viper_Q_Poison_Cloud_Orb",
        "Viper_E_Toxic_Screen_Wall",
        "Viper_X_Vipers_Pit",
    ),
    "Chamber": (
        "Chamber_C_Trademark_Slow",
        "Chamber_Q_Headhunter_Precision",
        "Chamber_E_Rendezvous_TP",
        "Chamber_X_Tour_De_Force",
    ),
    "Clove": (
        "Clove_C_Pick_Me_Up_Overheal",
        "Clove_Q_Meddle_Decay",
        "Clove_E_Ruse_OneWay_Smoke",
        "Clove_X_Not_Dead_Yet",
    ),
    "Iso": (
        "Iso_C_Contingency_Wall",
        "Iso_Q_Undercut_Vulnerable",
        "Iso_E_Double_Tap_Shield",
        "Iso_X_Kill_Contract",
    ),
    "Reyna": (
        "Reyna_C_Leer_Blind",
        "Reyna_Q_Devour_Heal",
        "Reyna_E_Dismiss_Intangible",
        "Reyna_X_Empress",
    ),
    "Gekko": (
        "Gekko_C_Mosh_Pit_Molly",
        "Gekko_Q_Wingman_Clear",
        "Gekko_E_Dizzy_Blind",
        "Gekko_X_Thrash",
    ),
    "Fade": (
        "Fade_C_Prowler_Clear",
        "Fade_Q_Seize_Tether",
        "Fade_E_Haunt_Info_Reveal",
        "Fade_X_Nightfall",
    ),
    "Breach": (
        "Breach_C_Aftershock_Clear",
        "Breach_Q_Flashpoint_Blind",
        "Breach_E_Fault_Line_Stun",
        "Breach_X_Rolling_Thunder",
    ),
    "Skye": (
        "Skye_C_Regrowth_Heal",
        "Skye_Q_Trailblazer_Dog_Clear",
        "Skye_E_Guiding_Light_Popflash",
        "Skye_X_Seekers",
    ),
    "Astra": (
        "Astra_C_Gravity_Well_Pull",
        "Astra_Q_Nova_Pulse_Concuss",
        "Astra_E_Nebula_Smoke",
        "Astra_X_Cosmic_Divide",
    ),
    "Brimstone": (
        "Brimstone_C_Stim_Beacon",
        "Brimstone_Q_Incendiary_Molly",
        "Brimstone_E_Sky_Smoke_Choke",
        "Brimstone_X_Orbital_Strike",
    ),
    "Phoenix": (
        "Phoenix_C_Blaze_Wall",
        "Phoenix_Q_Curveball_Flash",
        "Phoenix_E_Hot_Hands_Molly",
        "Phoenix_X_Run_It_Back",
    ),
    "Yoru": (
        "Yoru_C_Fakeout_Decoy",
        "Yoru_Q_Blindside_Flash",
        "Yoru_E_Gatecrash_TP",
        "Yoru_X_Dimensional_Drift",
    ),
    "Neon": (
        "Neon_C_Fast_Lane_Wall",
        "Neon_Q_Relay_Bolt_Stun",
        "Neon_E_High_Gear_Slide",
        "Neon_X_Overdrive",
    ),
    "Harbor": (
        "Harbor_C_Cascade_Wave",
        "Harbor_Q_Cove_Shield_Smoke",
        "Harbor_E_High_Tide_Wall",
        "Harbor_X_Reckoning",
    ),
    "Deadlock": (
        "Deadlock_C_GravNet_Crouch",
        "Deadlock_Q_Sonic_Sensor_Stun",
        "Deadlock_E_Barrier_Mesh_Hold",
        "Deadlock_X_Annihilation",
    ),
    "Vyse": (
        "Vyse_C_Razorvine_Slow",
        "Vyse_Q_Shear_Wall_Trap",
        "Vyse_E_Arc_Rose_Blind",
        "Vyse_X_Steel_Garden",
    ),
    "Sage": (
        "Sage_C_Barrier_Orb_Wall",
        "Sage_Q_Slow_Orb_Choke",
        "Sage_E_Healing_Orb",
        "Sage_X_Resurrection",
    ),
    "Tejo": (
        "Tejo_C_Stealth_Drone_Clear",
        "Tejo_Q_Special_Delivery_Concuss",
        "Tejo_E_Guided_Salvo_Flush",
        "Tejo_X_Armageddon",
    ),
    "Waylay": (
        "Waylay_C_Saturate_Hinder",
        "Waylay_Q_Lightspeed_Dash",
        "Waylay_E_Refract_Recall",
        "Waylay_X_Convergent_Paths",
    ),
    "Veto": (
        "Veto_C_Crosscut_TP",
        "Veto_Q_Chokehold_Tether",
        "Veto_E_Interceptor_Anchor",
        "Veto_X_Lockdown_Zone",
    ),
    "Miks": (
        "Miks_C_Harmonize_Stim",
        "Miks_Q_MPulse_Concuss",
        "Miks_E_Waveform_Smoke",
        "Miks_X_Bassquake",
    ),
}

KILL_ORB_GATED_ABILITIES = {
    "Reyna_Q_Devour_Heal",
    "Reyna_E_Dismiss_Intangible",
    "Clove_C_Pick_Me_Up_Overheal",
}
ENEMY_CORPSE_GATED_ABILITIES = {
    "Cypher_X_Neural_Theft",
}
ALLY_CORPSE_GATED_ABILITIES = {
    "Sage_X_Resurrection",
}
INSTANT_ESCAPE_SIGNATURE_AGENTS: Dict[str, Tuple[str, str]] = {
    "Reyna": ("Reyna_E_Dismiss_Intangible", "Reyna_C_Leer_Blind"),
    "Jett": ("Jett_E_Tailwind_Dash", "Jett_C_Cloudburst_Smoke"),
    "Chamber": ("Chamber_E_Rendezvous_TP", "Chamber_C_Trademark_Slow"),
    "Yoru": ("Yoru_E_Gatecrash_TP", "Yoru_Q_Blindside_Flash"),
    "Raze": ("Raze_Q_Blast_Pack_Satchel", "Raze_E_Paint_Shells_Nade"),
    "Waylay": ("Waylay_E_Refract_Recall", "Waylay_C_Saturate_Hinder"),
    "Veto": ("Veto_C_Crosscut_TP", "Veto_Q_Chokehold_Tether"),
}

# Slow channel / camera / drone abilities (>2.5s animation lock) that are banned in fast snap-decision regimes
SLOW_CHANNEL_UTILITY_TOKENS = {
    "Sova_C_Owl_Drone_Clear",
    "Skye_Q_Trailblazer_Dog_Clear",
    "Tejo_C_Stealth_Drone_Clear",
    "Cypher_E_Spycam_Info_Tag",
    "Raze_C_Boom_Bot_Clear",
    "Gekko_X_Thrash",
}

INITIATOR_AGENTS = {"Sova", "KAY/O", "Gekko", "Fade", "Breach", "Skye", "Tejo"}
CONTROLLER_AGENTS = {"Omen", "Viper", "Clove", "Astra", "Brimstone", "Harbor", "Miks"}
SENTINEL_AGENTS = {"Cypher", "Killjoy", "Chamber", "Deadlock", "Vyse", "Sage", "Veto"}
DUELIST_AGENTS = {"Jett", "Reyna", "Raze", "Iso", "Phoenix", "Yoru", "Neon", "Waylay"}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==============================================================================
# DATA STRUCTURES, ROUND BOUNDARY SEGMENTATION & SHARD LOADER
# ==============================================================================
@dataclass
class TrajectoryRecord:
    vod_name: str
    map_id: int
    agent_id: int
    is_defender: bool
    round_outcome: float
    states: np.ndarray
    actions: np.ndarray
    timestamps_ms: np.ndarray
    has_ground_truth: bool = False
    vision_states: Optional[np.ndarray] = None


def compute_round_ids_from_trajectory(states: np.ndarray, timestamps_ms: np.ndarray) -> np.ndarray:
    """
    Segments 4Hz combat trajectories into distinct rounds without false-splitting
    on teammate spectator camera switches or Reyna/Sage heals (requires genuine
    inter-round Buy Phase / ceremony time gaps > 12-14s).
    """
    seq_len = states.shape[0]
    round_ids = np.zeros(seq_len, dtype=np.int32)
    cur_round = 0
    for i in range(1, seq_len):
        dt_ms = float(timestamps_ms[i] - timestamps_ms[i - 1])
        hp_respawn = float(states[i, 20]) >= 0.85 and float(states[i - 1, 20]) <= 0.10 and dt_ms > 12000.0
        ally_reset = float(states[i, 28]) >= 5.0 and float(states[i - 1, 28]) <= 3.0 and dt_ms > 12000.0
        enemy_reset = float(states[i, 29]) >= 5.0 and float(states[i - 1, 29]) <= 3.0 and dt_ms > 12000.0
        if dt_ms > 14000.0 or hp_respawn or ally_reset or enemy_reset:
            cur_round += 1
        round_ids[i] = cur_round
    return round_ids


def get_same_round_bounds(
    round_ids: np.ndarray,
    t: int,
    pre_ticks: int,
    post_ticks: int,
) -> Tuple[int, int]:
    seq_len = len(round_ids)
    target_r = int(round_ids[t])
    w0 = t
    while w0 > max(0, t - pre_ticks) and int(round_ids[w0 - 1]) == target_r:
        w0 -= 1
    w1 = t + 1
    while w1 < min(seq_len, t + post_ticks) and int(round_ids[w1]) == target_r:
        w1 += 1
    return w0, w1


def _reconstruct_dynamic_round_timer(states: np.ndarray, timestamps_ms: np.ndarray) -> np.ndarray:
    s_out = states.copy()
    seq_len = s_out.shape[0]
    if seq_len == 0:
        return s_out

    round_ids = compute_round_ids_from_trajectory(s_out, timestamps_ms)
    round_start_ms = float(timestamps_ms[0])
    plant_start_ms: Optional[float] = None

    for i in range(seq_len):
        cur_ms = float(timestamps_ms[i])
        if i > 0 and round_ids[i] != round_ids[i - 1]:
            round_start_ms = cur_ms
            plant_start_ms = None

        is_planted = float(s_out[i, 27]) >= 0.5
        if is_planted:
            if plant_start_ms is None:
                plant_start_ms = cur_ms
            elapsed_plant_sec = max(0.0, (cur_ms - plant_start_ms) / 1000.0)
            s_out[i, 26] = float(np.clip(45.0 - elapsed_plant_sec, 4.0, 45.0))
        else:
            plant_start_ms = None
            elapsed_round_sec = max(0.0, (cur_ms - round_start_ms) / 1000.0)
            rem_sec = 98.0 - (elapsed_round_sec % 95.0)
            s_out[i, 26] = float(np.clip(rem_sec, 8.0, 100.0))

    return s_out


def has_backing_video_file(vod_name: str, vod_dir: str = r"C:\valorant-coach\data\raw_vods") -> Optional[str]:
    """
    Resolves both direct single-side VOD stems (`gt_abyss_reyna_atk_...`) AND
    halftime-split YouTube shard stems (`yt_<map>_<agent>_{atk|def}_full_<id>`)
    back to their backing `.mkv`/`.mp4` video file in `vod_dir`.
    """
    candidate_stems = [vod_name]
    for side_tag in ("_atk_", "_def_"):
        if side_tag in vod_name:
            candidate_stems.append(vod_name.replace(side_tag, "_", 1))
    if vod_name.endswith("_atk") or vod_name.endswith("_def"):
        candidate_stems.append(vod_name[:-4])

    for stem in candidate_stems:
        for ext in (".mkv", ".mp4"):
            cand = os.path.join(vod_dir, f"{stem}{ext}")
            if os.path.isfile(cand):
                return cand
    return None


def load_trajectory_records(
    shard_dir: str,
    dry_run: bool = False,
    only_with_video_in_dir: Optional[str] = None,
    phase3_only: bool = False,
) -> List[TrajectoryRecord]:
    records: List[TrajectoryRecord] = []
    skipped_legacy = 0
    skipped_swift = 0
    if os.path.isdir(shard_dir):
        meta_files = sorted(glob.glob(os.path.join(shard_dir, "*_meta.json")))
        for meta_path in meta_files:
            try:
                with open(meta_path, "r", encoding="utf-8") as fp:
                    meta = json.load(fp)
                stem = str(meta.get("vod_name", os.path.basename(meta_path).replace("_meta.json", "")))
                if not dry_run and "dryrun" in stem.lower():
                    continue
                if "swift" in stem.lower():
                    skipped_swift += 1
                    continue

                is_phase3_calibrated = (
                    "armor_active_ticks_4hz" in meta and "spike_planted_ticks_4hz" in meta
                )
                has_gt = bool(meta.get("has_ground_truth_actions", False))
                if phase3_only and not (is_phase3_calibrated or has_gt):
                    skipped_legacy += 1
                    continue

                if only_with_video_in_dir is not None and has_backing_video_file(stem, only_with_video_in_dir) is None:
                    continue

                s4_path = os.path.join(shard_dir, f"{stem}_states_4hz.npy")
                a4_path = os.path.join(shard_dir, f"{stem}_actions_4hz.npy")
                t4_path = os.path.join(shard_dir, f"{stem}_time_4hz.npy")
                v4_path = os.path.join(shard_dir, f"{stem}_vision_4hz.npy")
                if not (os.path.isfile(s4_path) and os.path.isfile(a4_path) and os.path.isfile(t4_path)):
                    continue

                states = np.load(s4_path).astype(np.float32)
                actions = np.load(a4_path).astype(np.float32)
                timestamps_ms = np.load(t4_path).astype(np.float32)
                if states.ndim != 2 or states.shape[1] != STATE_DIM or states.shape[0] < 8:
                    continue

                min_len = min(states.shape[0], actions.shape[0], timestamps_ms.shape[0])
                states = states[:min_len]
                if not is_phase3_calibrated:
                    states = _reconstruct_dynamic_round_timer(states, timestamps_ms[:min_len])

                vision_arr: Optional[np.ndarray] = None
                if os.path.isfile(v4_path):
                    try:
                        loaded_v = np.load(v4_path).astype(np.uint8)
                        if loaded_v.shape[0] >= min_len:
                            vision_arr = loaded_v[:min_len]
                    except Exception:
                        vision_arr = None

                records.append(
                    TrajectoryRecord(
                        vod_name=stem,
                        map_id=int(np.clip(int(meta.get("map_id", 0)), 0, NUM_MAPS_RESERVE - 1)),
                        agent_id=int(np.clip(int(meta.get("agent_id", 0)), 0, NUM_AGENTS_RESERVE - 1)),
                        is_defender=bool(meta.get("is_defender", meta.get("is_defender_side", False))),
                        round_outcome=float(meta.get("round_outcome", 1.0)),
                        states=states,
                        actions=actions[:min_len],
                        timestamps_ms=timestamps_ms[:min_len],
                        has_ground_truth=has_gt,
                        vision_states=vision_arr,
                    )
                )
            except Exception as exc:
                print(f"[WARN] Skipping malformed shard {meta_path}: {exc}")

    if skipped_swift > 0:
        print(f"[SWIFT-FILTER] Excluded {skipped_swift} IDM-only Swiftplay shard(s) from Engine A.")

    if phase3_only:
        total_steps = sum(r.states.shape[0] for r in records)
        gt_count = sum(1 for r in records if r.has_ground_truth)
        print(
            f"[PHASE3-FILTER] Retained {len(records)} clean Phase-3/GT shard(s) "
            f"({total_steps:,} 4Hz steps | {gt_count} GT) | Skipped {skipped_legacy} legacy shard(s)."
        )

    if not records and dry_run:
        rng = np.random.default_rng(42)
        T = 64
        synth_s = rng.uniform(0.1, 0.9, size=(T, STATE_DIM)).astype(np.float32)
        synth_s[:, 20] = 1.0
        synth_s[:, 21] = 1.0
        synth_s[:, 23] = 3.0
        synth_s[:, 24] = 7.0
        synth_s[:, 26] = np.linspace(100.0, 20.0, T).astype(np.float32)
        synth_s[:, 27] = 0.0
        synth_s[:, 28] = 5.0
        synth_s[:, 29] = 5.0
        synth_s[20:28, 20] = 0.05
        synth_a = np.zeros((T, ACTION_DIM), dtype=np.float32)
        synth_a[19:22, 6] = 1.0
        synth_t = np.arange(T, dtype=np.float32) * 250.0
        records.append(
            TrajectoryRecord(
                vod_name="gt_abyss_reyna_atk_dryrun",
                map_id=10,
                agent_id=11,
                is_defender=False,
                round_outcome=1.0,
                states=synth_s,
                actions=synth_a,
                timestamps_ms=synth_t,
                has_ground_truth=True,
                vision_states=np.zeros(T, dtype=np.uint8),
            )
        )
    return records


def load_trajectory_records_from_shards(shard_dir: str, phase3_only: bool = False) -> List[TrajectoryRecord]:
    return load_trajectory_records(shard_dir=shard_dir, dry_run=False, phase3_only=phase3_only)


class WorldModelTrajectoryDataset(Dataset):
    def __init__(
        self,
        records: List[TrajectoryRecord],
        seq_len: int = 128,
        stride: int = 32,
        filter_map_id: Optional[int] = None,
    ) -> None:
        self.records: List[TrajectoryRecord] = [
            r for r in records if (filter_map_id is None or r.map_id == filter_map_id)
        ]
        self.seq_len = min(seq_len, MAX_SEQ_LEN)
        self.windows: List[Tuple[int, int, int]] = []

        for r_idx, rec in enumerate(self.records):
            total_t = rec.states.shape[0]
            if total_t <= self.seq_len:
                self.windows.append((r_idx, 0, total_t))
            else:
                for start in range(0, total_t - self.seq_len + 1, stride):
                    self.windows.append((r_idx, start, start + self.seq_len))
                if (total_t - self.seq_len) % stride != 0:
                    self.windows.append((r_idx, total_t - self.seq_len, total_t))

        print(
            f"[WORLD-DATA] Loaded {len(self.records)} trajectory shard(s) "
            f"({len(self.windows)} causal sequence windows)."
        )

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        r_idx, start, end = self.windows[index]
        rec = self.records[r_idx]

        s_win = rec.states[start:end]
        a_win = rec.actions[start:end]
        cur_len = s_win.shape[0]

        s_pad = np.zeros((self.seq_len, STATE_DIM), dtype=np.float32)
        next_s_pad = np.zeros((self.seq_len, STATE_DIM), dtype=np.float32)
        a_pad = np.zeros((self.seq_len, ACTION_DIM), dtype=np.float32)
        mask = np.zeros((self.seq_len,), dtype=np.float32)

        s_pad[:cur_len] = s_win
        a_pad[:cur_len] = a_win
        mask[:cur_len] = 1.0

        if cur_len > 1:
            next_s_pad[: cur_len - 1] = s_win[1:]
            next_s_pad[cur_len - 1] = s_win[-1]
        else:
            next_s_pad[:cur_len] = s_win

        allies = np.clip(s_pad[:, 28], 1.0, 5.0)
        enemies = np.clip(s_pad[:, 29], 1.0, 5.0)
        hp = np.clip(s_pad[:, 20], 0.0, 1.0)
        armor = np.clip(s_pad[:, 21], 0.0, 1.0)
        wep_tier = np.clip(s_pad[:, 23] / 3.0, 0.0, 1.0)
        spike_planted = (s_pad[:, 27] >= 0.5).astype(np.float32)
        spike_sign = -0.35 if rec.is_defender else 0.35
        death_penalty = np.where(hp <= 0.10, -1.10, 0.0).astype(np.float32)

        man_adv_logit = (
            (allies - enemies) * 0.85
            + (hp - 0.5) * 1.15
            + death_penalty
            + spike_planted * spike_sign
            + (armor - 0.5) * 0.18
            + (wep_tier - 0.5) * 0.22
        )
        v_target = 1.0 / (1.0 + np.exp(-man_adv_logit))
        v_target = np.clip(v_target, 0.03, 0.97).astype(np.float32)

        return {
            "states": torch.from_numpy(s_pad),
            "next_states": torch.from_numpy(next_s_pad),
            "actions": torch.from_numpy(a_pad),
            "value_targets": torch.from_numpy(v_target),
            "mask": torch.from_numpy(mask),
            "map_id": torch.tensor(rec.map_id, dtype=torch.long),
            "agent_id": torch.tensor(rec.agent_id, dtype=torch.long),
        }


WorldModelDataset = WorldModelTrajectoryDataset


# ==============================================================================
# EXACT 32,279,478-PARAMETER CAUSAL WORLD & VALUE TRANSFORMER ARCHITECTURE
# (CHECKPOINT-LOCKED: DO NOT ALTER LAYER DIMENSIONS OR PARAMETER NAMES)
# ==============================================================================
class SwiGLUFeedForward(nn.Module):
    def __init__(self, d_model: int = D_MODEL, d_ff: int = D_FF_SWIGLU, dropout: float = DROPOUT_RATE) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=True)
        self.w_up = nn.Linear(d_model, d_ff, bias=True)
        self.w_down = nn.Linear(d_ff, d_model, bias=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class CausalTransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        d_ff: int = D_FF_SWIGLU,
        dropout: float = DROPOUT_RATE,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout_p = dropout

        self.ln_attn = nn.LayerNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)
        self.resid_dropout = nn.Dropout(dropout)

        self.ln_ffn = nn.LayerNorm(d_model)
        self.ffn = SwiGLUFeedForward(d_model=d_model, d_ff=d_ff, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.ln_attn(x)
        qkv = self.qkv_proj(h).reshape(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=True,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().reshape(B, T, C)
        x = x + self.resid_dropout(self.out_proj(attn_out))
        x = x + self.ffn(self.ln_ffn(x))
        return x


class CausalWorldValueTransformer35M(nn.Module):
    def __init__(
        self,
        state_dim: int = STATE_DIM,
        action_cond_dim: int = ACTION_COND_DIM,
        d_model: int = D_MODEL,
        n_layers: int = N_LAYERS,
        n_heads: int = N_HEADS,
        d_ff: int = D_FF_SWIGLU,
        max_seq_len: int = MAX_SEQ_LEN,
        num_maps: int = NUM_MAPS_RESERVE,
        num_agents: int = NUM_AGENTS_RESERVE,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        self.map_embedding = nn.Embedding(num_maps, d_model)
        self.agent_embedding = nn.Embedding(num_agents, d_model)
        self.pos_embedding = nn.Embedding(max_seq_len, d_model)

        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.action_cond_encoder = nn.Sequential(
            nn.Linear(action_cond_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.input_fusion = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

        self.blocks = nn.ModuleList(
            [
                CausalTransformerBlock(d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=DROPOUT_RATE)
                for _ in range(n_layers)
            ]
        )
        self.final_ln = nn.LayerNorm(d_model)

        self.next_state_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, state_dim),
        )

        self.action_trunk = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.LayerNorm(d_model),
        )
        self.mouse_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.SiLU(),
            nn.Linear(128, 2),
        )
        self.move_head = nn.Linear(d_model, 9)
        self.buttons_head = nn.Linear(d_model, 10)

        self.value_head = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.SiLU(),
            nn.LayerNorm(256),
            nn.Linear(256, 1),
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @staticmethod
    def encode_action_tensor_21d(actions: torch.Tensor) -> torch.Tensor:
        if actions.shape[-1] == ACTION_COND_DIM:
            return actions
        dx_dy = torch.clamp(actions[..., 0:2] / 500.0, -1.0, 1.0)
        move_idx = torch.clamp(actions[..., 2].long(), 0, 8)
        move_oh = F.one_hot(move_idx, num_classes=9).to(actions.dtype)
        raw_10 = actions[..., :ACTION_DIM]
        return torch.cat([dx_dy, move_oh, raw_10], dim=-1)

    def forward(
        self,
        states: torch.Tensor,
        map_ids: Optional[torch.Tensor] = None,
        agent_ids: Optional[torch.Tensor] = None,
        actions: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Dict[str, torch.Tensor]:
        B, T, _ = states.shape
        if T > self.max_seq_len:
            states = states[:, -self.max_seq_len :]
            if actions is not None:
                actions = actions[:, -self.max_seq_len :]
            T = self.max_seq_len

        if map_ids is None:
            map_ids = kwargs.get("map_id", torch.zeros(B, dtype=torch.long, device=states.device))
        if agent_ids is None:
            agent_ids = kwargs.get("agent_id", torch.zeros(B, dtype=torch.long, device=states.device))

        pos_idx = torch.arange(T, device=states.device).unsqueeze(0)
        h = self.state_encoder(states) + self.pos_embedding(pos_idx)
        h = h + self.map_embedding(map_ids).unsqueeze(1) + self.agent_embedding(agent_ids).unsqueeze(1)

        if actions is not None:
            act_21 = self.encode_action_tensor_21d(actions)
            h = h + self.action_cond_encoder(act_21)

        h = self.input_fusion(h)

        for blk in self.blocks:
            h = blk(h)

        h = self.final_ln(h)
        next_state = self.next_state_head(h)

        act_feat = self.action_trunk(h)
        mouse_pred = self.mouse_head(act_feat)
        move_logits = self.move_head(act_feat)
        btn_logits = self.buttons_head(act_feat)

        win_logit = self.value_head(h).squeeze(-1)
        win_prob = torch.sigmoid(win_logit)

        return {
            "next_state": next_state,
            "next_states": next_state,
            "win_logit": win_logit,
            "value_logit": win_logit,
            "win_prob": win_prob,
            "win_probs": win_prob,
            "mouse_pred": mouse_pred,
            "move_logits": move_logits,
            "btn_logits": btn_logits,
            "button_logits": btn_logits,
        }


def load_compatible_checkpoint(model: CausalWorldValueTransformer35M, ckpt_path: str, device: torch.device) -> bool:
    active_path = ckpt_path
    if not os.path.isfile(active_path):
        fp16_fallback = ckpt_path.replace("_v1.pt", "_fp16.pt")
        if os.path.isfile(fp16_fallback):
            active_path = fp16_fallback
        else:
            return False
    ckpt = torch.load(active_path, map_location=device, weights_only=True)
    sd = ckpt.get("model_state_dict", ckpt)
    sd_fp32 = {k: (v.float() if torch.is_floating_point(v) else v) for k, v in sd.items()}
    model.load_state_dict(sd_fp32, strict=True)
    print(f"[LOADED] Resumed foundation weights from: {active_path} ({len(sd_fp32)}/{len(model.state_dict())} tensors, strict=True)")
    return True


# ==============================================================================
# ACTIVE-GUNFIGHT COMBAT ISOLATION & HIGH-ELO TEMPO PRECONDITION SIMULATOR
# ==============================================================================
def _compute_calibrated_flick_px(actions_window: np.ndarray) -> float:
    valid_mags: List[float] = []
    for row in actions_window:
        dx = abs(float(row[0]))
        dy = abs(float(row[1]))
        if dx >= 475.0 and dy >= 475.0:
            continue
        if dx >= 495.0 or dy >= 495.0:
            dx = min(dx, 180.0)
            dy = min(dy, 95.0)
        mag = math.hypot(dx, dy)
        valid_mags.append(mag)

    if not valid_mags:
        return 38.0
    raw_max = max(valid_mags)
    if raw_max > 220.0:
        return round(140.0 + (raw_max - 220.0) * 0.25, 1)
    return round(raw_max, 1)


def _resolve_window_vision_impairment(
    vision_states: Optional[np.ndarray],
    w0: int,
    t: int,
    w1: int,
) -> str:
    if vision_states is None or vision_states.size == 0:
        return "CLEAR"
    v_end = min(int(vision_states.shape[0]), min(w1, t + 2))
    v_start = max(0, min(v_end, w0))
    if v_end <= v_start:
        return "CLEAR"
    sub = vision_states[v_start:v_end]
    if bool(np.any(sub == VISION_NEARSIGHTED)):
        return "NEARSIGHTED_BLIND"
    if bool(np.any(sub == VISION_FLASHED)):
        return "FULL_FLASH_BLIND"
    return "CLEAR"


def is_real_combat_engagement(
    states: np.ndarray,
    actions: np.ndarray,
    timestamps_ms: np.ndarray,
    t: int,
    round_ids: Optional[np.ndarray] = None,
    vision_states: Optional[np.ndarray] = None,
) -> bool:
    """
    Requires tick `t` to be the onset of a genuine POV combat engagement:
      1. Not in the opening Buy-Phase startup buffer of a full-length VOD (>30s -> skip <6.0s),
         with sustained live POV ticks in the round and no prior death earlier in the same round.
      2. Confirmed POV death (`hp_min_immediate <= 0.10` from `hp_before >= 0.20`): ALWAYS accepted
         so caught-out knife/utility/scoreboard/blind deaths are never filtered out for having 0 shots.
      3. Non-fatal engagement (`hp_min_immediate > 0.10`): strictly requires critical red-HP damage
         (`hp_min_immediate <= 0.35` and `hp_drop >= 0.55`, sustained) WITH a real gun equipped
         (`weapon_id >= 0.5`) and active gunfire (`LMB`/`RMB`), eliminating 100%-HP Trailblazer /
         orb / teleporter / smoke white-digit HP jitter false positives.
    """
    seq_len = states.shape[0]
    if t < 1 or t >= seq_len:
        return False

    # Skip opening Buy-Phase startup buffer on full-length VODs (blocks Round 0 @ 2.3s)
    if float(timestamps_ms[-1]) > 30000.0 and float(timestamps_ms[t]) < 6000.0:
        return False

    if round_ids is None:
        round_ids = compute_round_ids_from_trajectory(states, timestamps_ms)

    r_cur = int(round_ids[t])
    r_start = t
    while r_start > 0 and int(round_ids[r_start - 1]) == r_cur:
        r_start -= 1

    min_ticks_in_round = 6 if seq_len >= 60 else 2
    if (t - r_start) < min_ticks_in_round:
        return False

    if t > r_start and float(np.min(states[r_start:t, 20])) <= 0.10:
        return False

    w0, w1 = get_same_round_bounds(round_ids, t, pre_ticks=6, post_ticks=7)
    if (t - w0) < 1 or (w1 - t) < 1:
        return False

    dt_prev = float(timestamps_ms[t] - timestamps_ms[max(w0, t - 2)])
    if dt_prev > 1500.0 or dt_prev < 0.0:
        return False

    hp_before = float(np.max(states[w0 : t + 1, 20]))
    if hp_before <= 0.20:
        return False

    immediate_post_hp = states[t : min(w1, t + 4), 20]
    full_post_hp = states[t : w1, 20]
    if immediate_post_hp.size == 0 or full_post_hp.size == 0:
        return False

    hp_min_immediate = float(np.min(immediate_post_hp))
    hp_min_after = float(np.min(full_post_hp))
    hp_end_after = float(full_post_hp[-1])

    # Confirmed POV death (anchored by vod_extractor.py): always accept even if caught with knife/utility out
    if hp_min_immediate <= 0.10 and hp_before >= 0.20:
        return True

    # Non-fatal candidates: require critical red-HP damage (<= 35% HP, >= 55% drop) + active gunfire
    if hp_min_immediate > 0.35 or (hp_before - hp_min_immediate) < 0.55:
        return False
    if (hp_before - hp_end_after) < 0.50 and hp_min_after > 0.35:
        return False

    c0 = max(w0, t - 2)
    c1 = min(w1, t + 3)
    contact_act = actions[c0:c1]
    has_gun_equipped = bool(np.any(states[c0:c1, 23] >= 0.5))
    fired_at_contact = bool(np.any(contact_act[:, 6] > 0.5) or np.any(contact_act[:, 7] > 0.5))
    wasd_at_contact = bool(np.any(contact_act[:, 2] > 0.0))
    contact_flick_px = _compute_calibrated_flick_px(contact_act)
    was_vision_impaired = _resolve_window_vision_impairment(vision_states, w0, t, w1) != "CLEAR"

    if not has_gun_equipped and not was_vision_impaired:
        return False
    if not (fired_at_contact or was_vision_impaired):
        return False
    if fired_at_contact and not wasd_at_contact and contact_flick_px < 10.0 and not was_vision_impaired:
        return False

    return True


def classify_tactical_tempo_regime(
    agent_name: str,
    round_time_sec: float,
    is_post_plant: bool,
    allies_alive: int,
    enemies_alive: int,
    nearest_ally_dist: float,
    enemies_spotted: int,
    kill_secured: bool,
    shot_mechanics: str,
    max_flick_px: float,
) -> Tuple[str, str]:
    c_tok, q_tok, e_tok, _ = AGENT_ABILITY_CATALOG.get(
        agent_name, ("C_Util", "Q_Util", "E_Util", "X_Ult")
    )
    slow_toks = [tok for tok in (c_tok, q_tok, e_tok) if tok in SLOW_CHANNEL_UTILITY_TOKENS]
    slow_label = slow_toks[0] if slow_toks else "Slow_Setup_Utility"

    if kill_secured:
        return (
            "POST_KILL_ESCAPE",
            f"HIGH_RISK_BANNED ({slow_label} locks POV during enemy trade window)",
        )
    if round_time_sec <= 28.0 or is_post_plant:
        return (
            "TIME_PRESSURE_CRUNCH",
            f"HIGH_RISK_BANNED ({slow_label} burns 5.0s of critical round/spike clock)",
        )
    if nearest_ally_dist <= 0.14 and round_time_sec < 68.0:
        return (
            "SNAP_TRADE_WINDOW",
            f"HIGH_RISK_BANNED ({slow_label} locks POV in 5.0s animation and baits teammate at dist={nearest_ally_dist:.2f})",
        )
    if allies_alive > enemies_alive and round_time_sec < 72.0:
        return (
            "ADVANTAGE_PASSIVE_CROSSFIRE",
            f"MODERATE_RISK_AVOID (Hold {allies_alive}v{enemies_alive} crossfire instead of droning/peeking solo)",
        )
    if shot_mechanics in ("RUN_AND_GUN_SPRAY", "WALK_WHILE_SHOOTING") or max_flick_px >= 135.0:
        return (
            "MECHANICAL_SNAP_DUEL",
            f"HIGH_RISK_BANNED (Sudden contact requires 0-velocity deadzone burst, not {slow_label})",
        )
    if round_time_sec >= 55.0:
        return (
            "STRUCTURED_EARLY_EXEC",
            "LOW_RISK_PERMITTED (Sufficient early-round clock and cover to clear choke pockets)",
        )
    return (
        "MID_ROUND_ANGLE_ISOLATION",
        f"MODERATE_RISK_AVOID (Prefer instant {e_tok}/{q_tok} bounce over slow {slow_label} channel)",
    )


class CounterfactualRolloutSimulator:
    def __init__(self, model: CausalWorldValueTransformer35M, device: torch.device) -> None:
        self.model = model
        self.device = device

    @staticmethod
    def _get_pre_peek_ability_bitmask(
        states: np.ndarray,
        actions: np.ndarray,
        round_ids: np.ndarray,
        w0: int,
        t: int,
    ) -> int:
        mask = 0
        for idx in range(w0, t + 1):
            mask |= int(round(float(states[idx, 24])))

        r_cur = int(round_ids[t])
        r_start = t
        while r_start > 0 and int(round_ids[r_start - 1]) == r_cur:
            r_start -= 1

        c_casts = 0
        last_c_idx = -20
        prev_ab = 0
        for idx in range(r_start, t + 1):
            cur_ab = int(round(float(actions[idx, 8])))
            if ((cur_ab & (~prev_ab)) & 1) != 0 and (idx - last_c_idx) >= 6:
                c_casts += 1
                last_c_idx = idx
            prev_ab = cur_ab

        if c_casts >= 2:
            mask &= ~1
        elif (mask & 1) != 0 and float(states[t, 26]) < 52.0 and (t - r_start) > 48:
            mask &= ~1

        return mask

    @classmethod
    def compute_tactical_flags_and_trace(
        cls,
        agent_name: str,
        states: np.ndarray,
        actions: np.ndarray,
        t: int,
        round_ids: Optional[np.ndarray] = None,
        timestamps_ms: Optional[np.ndarray] = None,
        vision_states: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        seq_len = states.shape[0]
        if round_ids is None:
            if timestamps_ms is not None:
                round_ids = compute_round_ids_from_trajectory(states, timestamps_ms)
            else:
                round_ids = np.zeros(seq_len, dtype=np.int32)

        w0, w1 = get_same_round_bounds(round_ids, t, pre_ticks=6, post_ticks=7)
        s_t = states[t]

        enemies_before = int(np.clip(round(float(np.max(states[w0 : t + 1, 29]))), 1, 5))
        enemies_after = int(np.clip(round(float(np.min(states[t:w1, 29]))), 1, 5))
        kill_secured = bool((enemies_before - enemies_after) >= 1)

        allies_before = int(np.clip(round(float(np.max(states[w0 : t + 1, 28]))), 1, 5))
        allies_at_contact = int(np.clip(round(float(s_t[28])), 1, 5))
        enemies_at_contact = int(np.clip(round(float(s_t[29])), 1, 5))

        ally_casualty_present = bool(allies_at_contact < 5)
        enemy_corpse_present = bool(enemies_at_contact < 5 or kill_secured)
        pre_peek_bitmask = cls._get_pre_peek_ability_bitmask(states, actions, round_ids, w0, t)

        contact_w0 = max(w0, t - 2)
        contact_w1 = min(w1, t + 3)
        contact_shots = [idx for idx in range(contact_w0, contact_w1) if float(actions[idx, 6]) > 0.5]
        broad_shots = [idx for idx in range(w0, w1) if float(actions[idx, 6]) > 0.5]
        active_shots = contact_shots if contact_shots else broad_shots

        crouch_ticks = sum(1 for idx in range(contact_w0, contact_w1) if float(actions[idx, 4]) > 0.5)

        if not active_shots:
            shot_mechanics_flag = "DRY_PEEK_NO_SHOT"
            contact_move_code = int(np.clip(round(float(s_t[31])), 0, 2))
            contact_lmb_fired = False
        else:
            contact_lmb_fired = True
            shot_moves = [int(np.clip(round(float(states[idx, 31])), 0, 2)) for idx in active_shots]
            opening_shots = shot_moves[:2]

            if any(m == 0 for m in opening_shots):
                contact_move_code = 0
                if crouch_ticks >= 1 or len(active_shots) >= 2:
                    shot_mechanics_flag = "CROUCH_SPRAY_COMMIT" if crouch_ticks >= 1 else "STATIONARY_COUNTER_STRAFED"
                else:
                    shot_mechanics_flag = "STATIONARY_COUNTER_STRAFED"
            elif all(m == 2 for m in opening_shots):
                shot_mechanics_flag = "RUN_AND_GUN_SPRAY"
                contact_move_code = 2
            elif any(m == 1 for m in opening_shots):
                shot_mechanics_flag = "WALK_WHILE_SHOOTING"
                contact_move_code = 1
            else:
                shot_mechanics_flag = "STATIONARY_COUNTER_STRAFED"
                contact_move_code = 0

        max_flick_px = _compute_calibrated_flick_px(actions[max(w0, t - 2) : min(w1, t + 3)])
        if max_flick_px >= 135.0:
            aim_kinematics_flag = f"WIDE_PANIC_FLICK ({max_flick_px:.0f}px)"
        elif max_flick_px >= 45.0:
            aim_kinematics_flag = f"CONTROLLED_TARGET_SWITCH ({max_flick_px:.0f}px)"
        else:
            aim_kinematics_flag = f"PRE_AIMED_MICRO_ADJUST ({max_flick_px:.0f}px)"

        px, py = float(s_t[0]), float(s_t[1])
        ally_dists: List[float] = []
        for a_idx in range(2, 10, 2):
            ax, ay = float(s_t[a_idx]), float(s_t[a_idx + 1])
            if ax >= 0.0 and ay >= 0.0 and (abs(ax - px) > 1e-3 or abs(ay - py) > 1e-3):
                ally_dists.append(math.hypot(ax - px, ay - py))
        nearest_ally_dist = round(min(ally_dists) if ally_dists else 0.42, 3)
        spatial_spacing_flag = (
            f"ISOLATED_SOLO_UNTRADEABLE (dist={nearest_ally_dist:.2f})"
            if nearest_ally_dist > 0.24
            else f"TRADEABLE_ALLY_SPACING (dist={nearest_ally_dist:.2f})"
        )

        enemies_spotted_count = int(
            max(
                sum(1 for e_idx in range(10, 20, 2) if float(states[k, e_idx]) >= 0.05)
                for k in range(contact_w0, contact_w1)
            )
        )

        hp_before = round(float(np.max(states[w0 : t + 1, 20])), 2)
        post_hp_slice = states[t:w1, 20]
        hp_after = round(float(np.min(post_hp_slice)) if post_hp_slice.size > 0 else float(s_t[20]), 2)

        hp_before_pct = int(round(hp_before * 100))
        hp_after_pct = int(round(hp_after * 100))
        hp_contact_pct = int(np.clip(int(round(float(s_t[20]) * 100)), hp_after_pct, hp_before_pct))

        armor_norm = float(s_t[21])
        armor_points = 50 if armor_norm >= 0.75 else (25 if armor_norm >= 0.25 else 0)
        wep_id = float(s_t[23])
        weapon_tier = (
            "RIFLE_FULL_BUY" if wep_id >= 2.5 else ("SIDEARM_ECO" if wep_id >= 0.5 else "KNIFE_OR_UTILITY")
        )
        vision_impairment = _resolve_window_vision_impairment(vision_states, w0, t, w1)

        is_fatal_death = bool(hp_after <= 0.10)
        if is_fatal_death:
            punish_severity = (
                f"FATAL_TRADED_1_FOR_1 ({hp_before_pct}->0 HP)"
                if kill_secured
                else f"FATAL_DEATH_0_FOR_1 ({hp_before_pct}->0 HP)"
            )
            hp_transition_str = f"{hp_before_pct} -> 0 HP (DEAD)"
        else:
            punish_severity = f"HEAVY_HP_PUNISH ({hp_before_pct}->{hp_after_pct} HP)"
            hp_transition_str = f"{hp_before_pct} -> {hp_after_pct} HP"

        role_name = (
            "Duelist"
            if agent_name in DUELIST_AGENTS
            else "Initiator"
            if agent_name in INITIATOR_AGENTS
            else "Controller"
            if agent_name in CONTROLLER_AGENTS
            else "Sentinel"
        )

        round_time_sec = float(s_t[26])
        is_post_plant = bool(float(s_t[27]) >= 0.5)
        tempo_regime, anim_lock_risk = classify_tactical_tempo_regime(
            agent_name=agent_name,
            round_time_sec=round_time_sec,
            is_post_plant=is_post_plant,
            allies_alive=allies_at_contact,
            enemies_alive=enemies_at_contact,
            nearest_ally_dist=nearest_ally_dist,
            enemies_spotted=max(1, enemies_spotted_count),
            kill_secured=kill_secured,
            shot_mechanics=shot_mechanics_flag,
            max_flick_px=max_flick_px,
        )

        flags: Dict[str, Any] = {
            "round_segment_id": int(round_ids[t]),
            "agent_role": role_name,
            "tempo_regime": tempo_regime,
            "animation_lock_risk": anim_lock_risk,
            "vision_impairment": vision_impairment,
            "weapon_tier": weapon_tier,
            "armor_points": armor_points,
            "spike_planted": is_post_plant,
            "pre_peek_ability_bitmask": pre_peek_bitmask,
            "kill_secured_in_window": kill_secured,
            "enemy_corpse_available": enemy_corpse_present,
            "ally_corpse_available": ally_casualty_present,
            "shot_mechanics": shot_mechanics_flag,
            "aim_kinematics": aim_kinematics_flag,
            "ally_spacing": spatial_spacing_flag,
            "nearest_ally_dist": nearest_ally_dist,
            "max_flick_px": max_flick_px,
            "hp_before_pct": hp_before_pct,
            "hp_after_pct": 0 if is_fatal_death else hp_after_pct,
            "enemies_spotted_on_minimap": max(1, enemies_spotted_count),
            "punish_severity": punish_severity,
            "hp_transition": hp_transition_str,
        }

        idx_pre = w0
        idx_cur = t
        idx_post = w1 - 1
        move_names = {0: "STATIONARY", 1: "SHIFT_WALK", 2: "FULL_RUN"}

        def _cast_str(ac_vec: np.ndarray) -> str:
            ab_mask = int(round(float(ac_vec[8])))
            slots = [
                slot_char
                for bit_val, slot_char in ((1, "C"), (2, "Q"), (4, "E"), (8, "X"))
                if (ab_mask & bit_val) != 0
            ]
            return "+".join(slots) if slots else "NONE"

        pre_mv = int(np.clip(round(float(states[idx_pre, 31])), 0, 2))
        post_mv = 0 if is_fatal_death else int(np.clip(round(float(states[idx_post, 31])), 0, 2))

        raw_post_allies = int(np.clip(round(float(states[idx_post, 28])), 1, 5))
        if is_fatal_death:
            post_allies = max(1, min(raw_post_allies, allies_at_contact - 1))
        else:
            post_allies = min(raw_post_allies, allies_at_contact)

        post_enemies = enemies_after if kill_secured else min(int(round(float(states[idx_post, 29]))), enemies_at_contact)

        temporal_trace: List[Dict[str, Any]] = [
            {
                "stage": "-1.5s_approach",
                "hp_pct": hp_before_pct,
                "move_state": move_names.get(pre_mv, "STATIONARY"),
                "lmb_fired": bool(float(actions[idx_pre, 6]) > 0.5),
                "ability_cast": _cast_str(actions[idx_pre]),
                "man_count": f"{allies_before}v{enemies_before}",
            },
            {
                "stage": "0.0s_contact",
                "hp_pct": hp_contact_pct,
                "move_state": move_names.get(contact_move_code, "STATIONARY"),
                "lmb_fired": contact_lmb_fired,
                "ability_cast": _cast_str(actions[idx_cur]),
                "man_count": f"{allies_at_contact}v{enemies_at_contact}",
            },
            {
                "stage": "+1.5s_aftermath",
                "hp_pct": 0 if is_fatal_death else hp_after_pct,
                "move_state": "DEAD" if is_fatal_death else move_names.get(post_mv, "STATIONARY"),
                "lmb_fired": False if is_fatal_death else bool(float(actions[idx_post, 6]) > 0.5),
                "ability_cast": _cast_str(actions[idx_post]),
                "man_count": f"{post_allies}v{post_enemies}",
            },
        ]

        return flags, temporal_trace

    @staticmethod
    def _format_utility_list(
        agent_name: str,
        s_t: np.ndarray,
        kill_secured: bool = False,
        pre_peek_bitmask: Optional[int] = None,
    ) -> List[str]:
        bitmask = int(round(float(s_t[24]))) if pre_peek_bitmask is None else int(pre_peek_bitmask)
        ult_ratio = float(s_t[25])
        allies_alive = int(np.clip(round(float(s_t[28])), 1, 5))
        enemies_alive = int(np.clip(round(float(s_t[29])), 1, 5))

        c_tok, q_tok, e_tok, x_tok = AGENT_ABILITY_CATALOG.get(
            agent_name,
            (
                f"{agent_name}_C_Utility",
                f"{agent_name}_Q_Flash_or_Mobility",
                f"{agent_name}_E_Signature_Utility",
                f"{agent_name}_X_Ultimate",
            ),
        )

        raw_candidates: List[str] = []
        if (bitmask & 1) != 0:
            raw_candidates.append(c_tok)
        if (bitmask & 2) != 0:
            raw_candidates.append(q_tok)
        if (bitmask & 4) != 0:
            raw_candidates.append(e_tok)
        if ((bitmask & 8) != 0 and ult_ratio >= 0.85) or ult_ratio >= 0.95:
            raw_candidates.append(x_tok)

        if kill_secured and agent_name == "Reyna":
            if q_tok not in raw_candidates:
                raw_candidates.append(q_tok)
            if e_tok not in raw_candidates:
                raw_candidates.append(e_tok)
        elif kill_secured and agent_name == "Clove":
            if c_tok not in raw_candidates:
                raw_candidates.append(c_tok)

        valid_utils: List[str] = []
        for tok in raw_candidates:
            if tok in KILL_ORB_GATED_ABILITIES and not kill_secured:
                continue
            if tok in ENEMY_CORPSE_GATED_ABILITIES and not (enemies_alive < 5 or kill_secured):
                continue
            if tok in ALLY_CORPSE_GATED_ABILITIES and not (allies_alive < 5):
                continue
            if tok not in valid_utils:
                valid_utils.append(tok)

        if not valid_utils:
            return ["NONE_DEPLETED_PURE_GUNPLAY"]
        return valid_utils

    @classmethod
    def _classify_tactical_error_and_branches(
        cls,
        agent_name: str,
        states: np.ndarray,
        actions: np.ndarray,
        t: int,
        round_ids: Optional[np.ndarray] = None,
        vision_states: Optional[np.ndarray] = None,
    ) -> Tuple[str, List[Tuple[str, np.ndarray, np.ndarray]]]:
        s_t = states[t].copy()
        a_t = actions[t].copy()
        seq_len = states.shape[0]

        flags, _ = cls.compute_tactical_flags_and_trace(
            agent_name=agent_name,
            states=states,
            actions=actions,
            t=t,
            round_ids=round_ids,
            vision_states=vision_states,
        )
        kill_secured: bool = bool(flags["kill_secured_in_window"])
        shot_mech: str = str(flags["shot_mechanics"])
        pre_peek_bitmask: int = int(flags["pre_peek_ability_bitmask"])
        hp_before_pct: int = int(flags.get("hp_before_pct", int(round(float(s_t[20]) * 100))))
        enemies_spotted: int = int(flags.get("enemies_spotted_on_minimap", 1))
        nearest_ally_dist: float = float(flags.get("nearest_ally_dist", 0.18))
        max_flick_px: float = float(flags.get("max_flick_px", 45.0))
        allies_alive: int = int(np.clip(round(float(s_t[28])), 1, 5))
        enemies_alive: int = int(np.clip(round(float(s_t[29])), 1, 5))
        round_time_sec: float = float(s_t[26])
        is_post_plant: bool = bool(float(s_t[27]) >= 0.5)
        tempo_regime: str = str(flags.get("tempo_regime", "MID_ROUND_ANGLE_ISOLATION"))
        vision_impairment: str = str(flags.get("vision_impairment", "CLEAR"))
        weapon_tier: str = str(flags.get("weapon_tier", "RIFLE_FULL_BUY"))

        legal_utils = cls._format_utility_list(
            agent_name=agent_name,
            s_t=s_t,
            kill_secured=kill_secured,
            pre_peek_bitmask=pre_peek_bitmask,
        )
        utility_depleted = legal_utils == ["NONE_DEPLETED_PURE_GUNPLAY"]

        snap_legal_utils = [
            u
            for u in legal_utils
            if (tempo_regime == "STRUCTURED_EARLY_EXEC" or u not in SLOW_CHANNEL_UTILITY_TOKENS)
        ]
        fast_utils = snap_legal_utils if snap_legal_utils else legal_utils

        if round_ids is not None:
            w0, w1 = get_same_round_bounds(round_ids, t, pre_ticks=6, post_ticks=6)
        else:
            w0, w1 = max(0, t - 6), min(seq_len, t + 6)

        cast_util_before = bool(np.any(actions[w0 : t + 1, 8] > 0.0))
        cast_escape_after = bool(np.any(actions[t:w1, 8] >= 2.0))

        c_tok, q_tok, e_tok, _ = AGENT_ABILITY_CATALOG.get(
            agent_name,
            (
                f"{agent_name}_C_Utility",
                f"{agent_name}_Q_Utility",
                f"{agent_name}_E_Signature_Utility",
                f"{agent_name}_X_Ultimate",
            ),
        )

        branches: List[Tuple[str, np.ndarray, np.ndarray]] = []

        def _make_cf_state(hp_recovery: float = 0.90) -> np.ndarray:
            s_cf = s_t.copy()
            s_cf[20] = max(hp_recovery, float(s_t[20]))
            s_cf[30:32] = 0.0
            return s_cf

        # 0. Vision-Impaired Engagement (Hit by Omen Paranoia / Fade / Reyna Nearsight or Full Flash)
        if vision_impairment in ("NEARSIGHTED_BLIND", "FULL_FLASH_BLIND"):
            impair_label = (
                "enemy nearsight (Omen Paranoia / Fade / Reyna blind)"
                if vision_impairment == "NEARSIGHTED_BLIND"
                else "a full enemy flash"
            )
            blunder_desc = (
                f"Took {impair_label} in an exposed lane ({shot_mech}) and stayed in the swing path "
                "instead of immediately breaking line of sight behind hard cover until vision cleared"
            )
            b1_label = (
                "Immediately give up the exposed angle and tuck behind hard cover when hit by enemy "
                "nearsight/flash, waiting ~2.0s for vision to clear before re-peeking with your teammate"
            )
            s_b1 = _make_cf_state(0.92)
            a_b1 = np.zeros_like(a_t)
            branches.append((b1_label, s_b1, a_b1))

            s_b2 = _make_cf_state(0.86)
            s_b2[0] = float(np.clip(s_t[0] * 0.7 + s_t[2] * 0.3, 0.0, 1.0))
            s_b2[1] = float(np.clip(s_t[1] * 0.7 + s_t[3] * 0.3, 0.0, 1.0))
            a_b2 = np.zeros_like(a_t)
            branches.append(
                ("Reposition 3m deeper toward your nearest teammate to hold a passive anti-flash crossfire", s_b2, a_b2)
            )

            s_b3 = _make_cf_state(0.82)
            a_b3 = np.zeros_like(a_t)
            branches.append(
                ("Play anti-flash off-angle near cover so you can dodge nearsight/flash utility without dying blind", s_b3, a_b3)
            )
            return blunder_desc, branches

        # 1. Utility-Depleted Pure Gunplay Branches
        if utility_depleted:
            if weapon_tier == "KNIFE_OR_UTILITY" and shot_mech == "DRY_PEEK_NO_SHOT":
                blunder_desc = (
                    f"Swung into an uncleared lane with knife or utility out (0 {agent_name} utility available) "
                    "and got caught mid-weapon-equip before firing a shot"
                )
                b1_label = (
                    "Equip your rifle before crossing any contested choke, pre-aim head level at 0 velocity, "
                    "and slice the angle with your nearest teammate"
                )
            elif kill_secured:
                blunder_desc = (
                    f"Secured a kill with 0 {agent_name} utility remaining ({shot_mech}) but stayed exposed "
                    "in the trade lane instead of immediately tucking behind cover"
                )
                b1_label = (
                    "With utility depleted after securing the opening pick, immediately tuck behind hard cover "
                    "and reset to a passive crossfire with your teammate to deny the 1-for-1 trade"
                )
            elif hp_before_pct <= 45:
                blunder_desc = (
                    f"Re-peeked a contested rifle lane at critical health ({hp_before_pct} HP, {shot_mech}) "
                    f"with 0 {agent_name} utility charges remaining instead of holding a passive crossfire behind a full-HP teammate"
                )
                b1_label = (
                    f"At {hp_before_pct} HP with utility depleted, tuck into cover and hold a passive crossfire "
                    f"so your nearest full-HP teammate takes first contact"
                )
            elif shot_mech in ("RUN_AND_GUN_SPRAY", "WALK_WHILE_SHOOTING"):
                orb_clause = " and no Soul Orb spawned" if agent_name == "Reyna" else ""
                blunder_desc = (
                    f"Committed to a moving {shot_mech} with 0 pre-peek utility charges remaining "
                    f"(no {c_tok} available{orb_clause}) instead of counter-strafing or playing a crossfire"
                )
                b1_label = (
                    "With utility depleted, release WASD to counter-strafe to 0 velocity, fire a tight "
                    "2-bullet burst from tight cover, and immediately tuck to play off your teammate's contact"
                )
            else:
                blunder_desc = (
                    f"Wide-swung dry into a pre-aimed angle ({shot_mech}) with 0 {agent_name} utility charges "
                    "remaining instead of shoulder-jiggling to bait the shot or holding a passive crossfire"
                )
                b1_label = (
                    "With utility depleted, shoulder-jiggle at 0 velocity to bait the defender's opening shot "
                    "and reposition 3m toward your nearest teammate to hold a tradeable double-swing"
                )

            s_b1 = _make_cf_state(0.90)
            a_b1 = np.zeros_like(a_t)
            branches.append((b1_label, s_b1, a_b1))

            s_b2 = _make_cf_state(0.85)
            s_b2[0] = float(np.clip(s_t[0] * 0.7 + s_t[2] * 0.3, 0.0, 1.0))
            s_b2[1] = float(np.clip(s_t[1] * 0.7 + s_t[3] * 0.3, 0.0, 1.0))
            a_b2 = np.zeros_like(a_t)
            branches.append(
                ("Reposition 3m toward nearest alive teammate to hold a stationary tradeable crossfire", s_b2, a_b2)
            )

            s_b3 = _make_cf_state(0.81)
            a_b3 = np.zeros_like(a_t)
            branches.append(
                ("Hold a tight off-angle at 0 velocity and tuck into cover after the first 2-bullet burst", s_b3, a_b3)
            )
            return blunder_desc, branches

        # 2. Agent-Specific Sova / Omen / Cypher Branches (High-ELO Tempo-Aware)
        if agent_name == "Sova":
            has_recon = "Sova_E_Recon_Bolt_Info_Check" in legal_utils
            has_shock = "Sova_Q_Shock_Bolt_Chip" in legal_utils
            has_drone = "Sova_C_Owl_Drone_Clear" in legal_utils
            fast_sova_tok = (
                "Sova_E_Recon_Bolt_Info_Check"
                if has_recon
                else ("Sova_Q_Shock_Bolt_Chip" if has_shock else fast_utils[0])
            )

            if tempo_regime == "TIME_PRESSURE_CRUNCH" and round_time_sec <= 28.0:
                blunder_desc = (
                    f"Forced an exposed {shot_mech} peek under severe clock pressure ({int(round(round_time_sec))}s left, "
                    f"{max_flick_px:.0f}px flick) without a fast {fast_sova_tok} check or synchronized teammate trade"
                )
                b1_label = (
                    f"With {int(round(round_time_sec))}s left, skip Sova_C_Owl_Drone_Clear to avoid a 5s animation lock; "
                    f"bounce a snap {fast_sova_tok} off the wall and counter-strafe to 0 velocity for a 2v1 trade swing"
                )
            elif tempo_regime == "ADVANTAGE_PASSIVE_CROSSFIRE":
                blunder_desc = (
                    f"Overheated in a {allies_alive}v{enemies_alive} man advantage ({shot_mech}, {max_flick_px:.0f}px flick) "
                    f"by dry-swinging solo instead of holding a passive crossfire with your teammate (dist={nearest_ally_dist:.2f})"
                )
                b1_label = (
                    f"In a {allies_alive}v{enemies_alive} advantage, do not enter a vulnerable Sova_C_Owl_Drone_Clear animation or peek solo; "
                    f"hold a passive crossfire with your teammate (dist={nearest_ally_dist:.2f}) and fire {fast_sova_tok} on enemy contact"
                )
            elif tempo_regime == "SNAP_TRADE_WINDOW":
                blunder_desc = (
                    f"Swung out of sync with your entry teammate (dist={nearest_ally_dist:.2f}, {shot_mech}, {max_flick_px:.0f}px flick) "
                    f"instead of firing a fast {fast_sova_tok} or trading their contact at 0 velocity"
                )
                b1_label = (
                    f"With your teammate in immediate contact range (dist={nearest_ally_dist:.2f}), skip slow drone channels; "
                    f"fire a snap {fast_sova_tok} and counter-strafe to 0 velocity to guarantee the 2v1 trade"
                )
            elif shot_mech in ("RUN_AND_GUN_SPRAY", "WALK_WHILE_SHOOTING"):
                blunder_desc = (
                    f"Swung angle while moving ({shot_mech}, {max_flick_px:.0f}px flick) without deadzoning to 0 velocity "
                    f"or bouncing {fast_sova_tok} to reveal the defender first"
                )
                b1_label = (
                    f"Bounce {fast_sova_tok} off the back wall to force the defender to turn, then release WASD to "
                    "deadzone at 0 velocity for a tight 2-bullet head-level burst"
                )
            elif max_flick_px >= 135.0:
                blunder_desc = (
                    f"Entered the duel with off-target crosshair placement requiring a {max_flick_px:.0f}px flick ({shot_mech}) "
                    f"instead of pre-aiming head level or bouncing {fast_sova_tok} first"
                )
                b1_label = (
                    f"Pre-aim head level on the common holding pocket before peeking, bounce {fast_sova_tok} to flush "
                    "or reveal the defender, and fire a controlled 2-bullet burst at 0 velocity"
                )
            elif has_drone and tempo_regime == "STRUCTURED_EARLY_EXEC":
                blunder_desc = (
                    "Dry-peeked common holding angle without prior Sova_E_Recon_Bolt_Info_Check "
                    "or Sova_C_Owl_Drone_Clear info, walking into a pre-aimed crosshair"
                )
                b1_label = (
                    "Fire Sova_E_Recon_Bolt_Info_Check off the back-wall bounce to reveal the defender and "
                    "clear close pockets with Sova_C_Owl_Drone_Clear before swinging at 0 velocity"
                )
            else:
                blunder_desc = (
                    f"Dry-peeked common holding angle ({shot_mech}) without prior {fast_sova_tok} "
                    "or a tight shoulder-jiggle, walking into a pre-aimed crosshair"
                )
                b1_label = (
                    f"Use {fast_sova_tok} off the back wall to displace or reveal the holder "
                    "and swing at 0 velocity with your nearest teammate"
                )

            s_b1 = _make_cf_state(0.92)
            a_b1 = np.zeros_like(a_t)
            a_b1[8] = 4.0
            branches.append((b1_label, s_b1, a_b1))

            s_b2 = _make_cf_state(0.86)
            s_b2[0] = float(np.clip(s_t[0] * 0.7 + s_t[2] * 0.3, 0.0, 1.0))
            s_b2[1] = float(np.clip(s_t[1] * 0.7 + s_t[3] * 0.3, 0.0, 1.0))
            a_b2 = np.zeros_like(a_t)
            a_b2[8] = 2.0
            branches.append(
                (
                    "Bounce Sova_Q_Shock_Bolt_Chip into the cubby pocket to chip and flush the anchor "
                    "while holding a stationary tradeable crossfire with your teammate",
                    s_b2,
                    a_b2,
                )
            )

            s_b3 = _make_cf_state(0.82)
            a_b3 = np.zeros_like(a_t)
            a_b3[8] = 1.0
            branches.append(
                (
                    "Shoulder-jiggle at 0 velocity to bait the defender's first shot and tuck behind cover "
                    "to play a 2v1 crossfire with your teammate",
                    s_b3,
                    a_b3,
                )
            )
            return blunder_desc, branches

        if agent_name == "Omen":
            if shot_mech in ("RUN_AND_GUN_SPRAY", "WALK_WHILE_SHOOTING"):
                blunder_desc = (
                    f"Committed to a moving spray ({shot_mech}) into a multi-angle without "
                    "casting Omen_Q_Paranoia_Blind_Swing or isolating sightlines with Omen_E_Dark_Cover_OneWay_Smoke"
                )
            else:
                blunder_desc = (
                    "Swung dry into a multi-enemy crossfire without blinding the lane with "
                    "Omen_Q_Paranoia_Blind_Swing or dropping Omen_E_Dark_Cover_OneWay_Smoke to isolate a 1v1"
                )

            s_b1 = _make_cf_state(0.92)
            a_b1 = np.zeros_like(a_t)
            a_b1[8] = 2.0
            b1_label = (
                "Cast Omen_Q_Paranoia_Blind_Swing through the chokepoint wall before swinging to nearsight "
                "stacked enemies, and deploy Omen_E_Dark_Cover_OneWay_Smoke to isolate a clean 1v1"
            )
            branches.append((b1_label, s_b1, a_b1))

            s_b2 = _make_cf_state(0.86)
            s_b2[0] = float(np.clip(s_t[0] * 0.7 + s_t[2] * 0.3, 0.0, 1.0))
            s_b2[1] = float(np.clip(s_t[1] * 0.7 + s_t[3] * 0.3, 0.0, 1.0))
            a_b2 = np.zeros_like(a_t)
            a_b2[8] = 1.0
            branches.append(
                (
                    "Channel Omen_C_Shrouded_Step_Reposition behind Omen_E_Dark_Cover_OneWay_Smoke to "
                    "reposition to an elevated off-angle and break enemy crosshair placement",
                    s_b2,
                    a_b2,
                )
            )

            s_b3 = _make_cf_state(0.82)
            a_b3 = np.zeros_like(a_t)
            a_b3[8] = 4.0
            branches.append(
                (
                    "Hold a stationary crossfire behind Omen_E_Dark_Cover_OneWay_Smoke with your nearest "
                    "teammate to punish enemies pushing blind through the smoke",
                    s_b3,
                    a_b3,
                )
            )
            return blunder_desc, branches

        if agent_name == "Cypher":
            hold_context = "post-plant spike hold" if is_post_plant else "site-anchor hold"
            if shot_mech in ("RUN_AND_GUN_SPRAY", "WALK_WHILE_SHOOTING"):
                blunder_desc = (
                    f"Overheated with a moving wide-swing ({shot_mech}) during {hold_context} instead of "
                    "activating Cypher_Q_Cyber_Cage_Activation and playing off Cypher_C_Trapwire_Crossfire"
                )
            else:
                blunder_desc = (
                    f"Overheated with an exposed dry swing during {hold_context} instead of popping "
                    "Cypher_Q_Cyber_Cage_Activation and letting Cypher_C_Trapwire_Crossfire tether the push"
                )

            s_b1 = _make_cf_state(0.93)
            a_b1 = np.zeros_like(a_t)
            a_b1[8] = 3.0
            b1_label = (
                "Activate Cypher_Q_Cyber_Cage_Activation to deny enemy vision and hold a stationary "
                "Cypher_C_Trapwire_Crossfire angle to spam the tethered attacker through the cage"
            )
            branches.append((b1_label, s_b1, a_b1))

            s_b2 = _make_cf_state(0.86)
            s_b2[0] = float(np.clip(s_t[0] * 0.7 + s_t[2] * 0.3, 0.0, 1.0))
            s_b2[1] = float(np.clip(s_t[1] * 0.7 + s_t[3] * 0.3, 0.0, 1.0))
            a_b2 = np.zeros_like(a_t)
            a_b2[8] = 4.0
            branches.append(
                (
                    "Tuck into unbreakable cover, tag the entry with Cypher_E_Spycam_Info_Tag, and swing "
                    "only on contact with Cypher_C_Trapwire_Crossfire",
                    s_b2,
                    a_b2,
                )
            )

            s_b3 = _make_cf_state(0.82)
            a_b3 = np.zeros_like(a_t)
            a_b3[8] = 2.0
            branches.append(
                (
                    "Pop one-way Cypher_Q_Cyber_Cage_Activation on the choke and counter-strafe to 0 velocity "
                    "to isolate enemy feet without exposing your head",
                    s_b3,
                    a_b3,
                )
            )
            return blunder_desc, branches

        # 3. Post-Kill Escape Failure (Reyna Soul Orb Dismiss / Jett Dash / Chamber TP)
        if agent_name in INSTANT_ESCAPE_SIGNATURE_AGENTS and kill_secured and not cast_escape_after:
            esc_tok, setup_tok = INSTANT_ESCAPE_SIGNATURE_AGENTS[agent_name]
            if agent_name == "Reyna":
                blunder_desc = (
                    "Secured an opening kill (Soul Orb active) but lingered in the trade lane instead of "
                    "immediately pressing Reyna_E_Dismiss_Intangible or Reyna_Q_Devour_Heal, getting traded 1-for-1"
                )
                escape_label = (
                    "Immediately cast Reyna_E_Dismiss_Intangible on the Soul Orb right after the kill "
                    "to go intangible and reposition out of the enemy trade line"
                )
            else:
                blunder_desc = (
                    f"Secured an opening pick but stayed exposed in the choke instead of immediately "
                    f"activating {esc_tok} to escape the enemy trade"
                )
                escape_label = (
                    f"Immediately activate {esc_tok} into cover right after the kill and deploy "
                    f"{setup_tok} to deny the enemy trade"
                )

            s_b1 = _make_cf_state(0.94)
            a_b1 = np.zeros_like(a_t)
            a_b1[8] = 4.0
            branches.append((escape_label, s_b1, a_b1))

        # 4. Low-HP Ego Peek (<= 45 HP with utility available)
        elif hp_before_pct <= 45:
            legal_pre_tok = fast_utils[0]
            blunder_desc = (
                f"Initiated an exposed Low-HP Ego Peek at {hp_before_pct} HP ({shot_mech}, {max_flick_px:.0f}px flick) "
                f"without throwing {legal_pre_tok} first or letting a full-HP teammate take first contact"
            )
            b1_label = (
                f"At {hp_before_pct} HP, cast {legal_pre_tok} through cover and hold a passive trade crossfire "
                f"behind your nearest full-HP teammate instead of taking a dry 50/50 entry swing"
            )
            s_b1 = _make_cf_state(0.91)
            a_b1 = np.zeros_like(a_t)
            a_b1[8] = 1.0 if agent_name == "Reyna" else 4.0
            branches.append((b1_label, s_b1, a_b1))

        # 5. Multi-Enemy Crossfire Swing (2+ enemies spotted on minimap)
        elif enemies_spotted >= 2:
            legal_pre_tok = fast_utils[0]
            blunder_desc = (
                f"Wide-swung into a {enemies_spotted}-enemy crossfire spotted on the minimap ({shot_mech}) "
                f"without casting {legal_pre_tok} to nearsight the deep angle or slicing the corner to isolate a 1v1"
            )
            b1_label = (
                f"Cast {legal_pre_tok} to blind the stacked sightline first, then micro-strafe at 0 velocity "
                f"to isolate a 1v1 against the close angle without exposing yourself to both defenders"
            )
            s_b1 = _make_cf_state(0.92)
            a_b1 = np.zeros_like(a_t)
            a_b1[8] = 1.0 if agent_name == "Reyna" else 4.0
            branches.append((b1_label, s_b1, a_b1))

        # 6. Solo Untradeable Isolation Push (ally spacing > 0.24 with teammates alive)
        elif nearest_ally_dist > 0.24 and allies_alive >= 2:
            legal_pre_tok = fast_utils[0]
            blunder_desc = (
                f"Pushed solo beyond tradeable spacing (ally dist={nearest_ally_dist:.2f} > 0.24, {shot_mech}) "
                f"without throwing {legal_pre_tok} or waiting 1.5s for your trail teammate to close for a double-swing"
            )
            b1_label = (
                f"Hold tight cover for 1.5s until your nearest teammate closes within <=0.18 minimap units, "
                f"then cast {legal_pre_tok} and swing together at 0 velocity"
            )
            s_b1 = _make_cf_state(0.91)
            a_b1 = np.zeros_like(a_t)
            a_b1[8] = 1.0 if agent_name == "Reyna" else 4.0
            branches.append((b1_label, s_b1, a_b1))

        # 7. True Moving Run-and-Gun / Walk Spray
        elif shot_mech in ("RUN_AND_GUN_SPRAY", "WALK_WHILE_SHOOTING"):
            legal_pre_tok = fast_utils[0]
            blunder_desc = (
                f"Committed to a moving {shot_mech} without counter-strafing to 0 velocity "
                f"or priming the angle with {legal_pre_tok} (no Soul Orb spawned without a kill)"
                if agent_name == "Reyna"
                else f"Fired weapon while moving ({shot_mech}) without counter-strafing to 0 velocity "
                f"or setting up the duel with {legal_pre_tok}"
            )
            s_b1 = _make_cf_state(0.91)
            a_b1 = a_t.copy()
            a_b1[2] = 0.0
            a_b1[8] = 1.0 if agent_name == "Reyna" else 4.0
            b1_label = (
                f"Cast {legal_pre_tok} before swinging, then release WASD to counter-strafe to 0 velocity "
                "for an accurate 2-bullet head-level burst before tucking behind cover"
            )
            branches.append((b1_label, s_b1, a_b1))

        # 8. Stationary Counter-Strafed / Crouch-Spray Commit / Wide Panic Flick
        else:
            if agent_name == "Reyna":
                if max_flick_px >= 135.0:
                    blunder_desc = (
                        f"Entered the peek with un-centered crosshair placement requiring a {max_flick_px:.0f}px panic flick "
                        f"({shot_mech}) without throwing Reyna_C_Leer_Blind first to disrupt the defender's pre-aim"
                    )
                elif shot_mech == "CROUCH_SPRAY_COMMIT":
                    blunder_desc = (
                        "Counter-strafed but over-committed to a stationary crouch-spray in the defender's pre-aimed "
                        "sightline without throwing Reyna_C_Leer_Blind first or tucking after a 2-bullet burst"
                    )
                else:
                    blunder_desc = (
                        f"Dry-swung into a pre-aimed angle ({shot_mech}) without throwing Reyna_C_Leer_Blind "
                        "first and took heavy damage without securing a kill (no Soul Orb spawned for Dismiss)"
                    )
                b1_label = (
                    "Throw Reyna_C_Leer_Blind high or low through the wall to nearsight the angle holder, "
                    "pre-aim the head-level pocket at 0 velocity, and fire a tight 2-bullet burst before tucking"
                )
                util_bit = 1.0
            elif agent_name == "Clove":
                blunder_desc = (
                    f"Dry-peeked contested choke ({shot_mech}) without dropping Clove_E_Ruse_OneWay_Smoke "
                    "or throwing Clove_Q_Meddle_Decay to decay the holder"
                )
                b1_label = (
                    "Deploy Clove_E_Ruse_OneWay_Smoke on the choke and throw Clove_Q_Meddle_Decay into the "
                    "pocket before swinging at 0 velocity (saving Clove_C_Pick_Me_Up_Overheal for post-kill)"
                )
                util_bit = 6.0
            elif agent_name == "Iso":
                blunder_desc = (
                    f"Swung contested angle ({shot_mech}) without priming Iso_E_Double_Tap_Shield focus or "
                    "applying Vulnerable with Iso_Q_Undercut_Vulnerable"
                )
                b1_label = (
                    "Prime Iso_E_Double_Tap_Shield before peeking and fire Iso_Q_Undercut_Vulnerable through "
                    "cover so the defender is vulnerable when you counter-strafe at 0 velocity"
                )
                util_bit = 6.0
            elif agent_name in INITIATOR_AGENTS and not cast_util_before:
                blunder_desc = (
                    f"Dry-peeked contested angle ({shot_mech}) without clearing or blinding first with "
                    f"{e_tok} or {q_tok}"
                )
                b1_label = (
                    f"Cast {e_tok} to gather info and follow up with {q_tok} to blind/displace the holder "
                    "before swinging at 0 velocity"
                )
                util_bit = 4.0
            elif agent_name in CONTROLLER_AGENTS and not cast_util_before:
                blunder_desc = (
                    f"Swung dry into multiple enemy sightlines ({shot_mech}) without deploying {e_tok} "
                    f"or disrupting the anchor with {q_tok}"
                )
                b1_label = (
                    f"Deploy {e_tok} to block crossfire sightlines and cast {q_tok} before peeking "
                    "the isolated 1v1 angle at 0 velocity"
                )
                util_bit = 4.0
            elif agent_name in SENTINEL_AGENTS:
                blunder_desc = (
                    f"Overheated with an exposed dry swing ({shot_mech}) instead of anchoring passively "
                    f"behind {e_tok} and {c_tok}"
                )
                b1_label = (
                    f"Hold disciplined non-peek timing behind {e_tok} and swing at 0 velocity only when "
                    f"{c_tok} triggers on the enemy push"
                )
                util_bit = 4.0
            else:
                blunder_desc = (
                    f"Over-committed to an exposed duel ({shot_mech}) without setting up the peek with "
                    f"{c_tok} / {q_tok} or immediately disengaging with {e_tok}"
                )
                b1_label = (
                    f"Use {c_tok} or {q_tok} to break the enemy sightline before peeking at 0 velocity, "
                    f"and buffer {e_tok} to disengage if multiple enemies are spotted"
                )
                util_bit = 4.0

            s_b1 = _make_cf_state(0.92)
            a_b1 = np.zeros_like(a_t)
            a_b1[8] = util_bit
            branches.append((b1_label, s_b1, a_b1))

        s_b2 = _make_cf_state(0.85)
        s_b2[0] = float(np.clip(s_t[0] * 0.7 + s_t[2] * 0.3, 0.0, 1.0))
        s_b2[1] = float(np.clip(s_t[1] * 0.7 + s_t[3] * 0.3, 0.0, 1.0))
        a_b2 = np.zeros_like(a_t)
        branches.append(
            ("Reposition 3m toward nearest alive teammate to hold a stationary tradeable crossfire", s_b2, a_b2)
        )

        s_b3 = _make_cf_state(0.81)
        a_b3 = np.zeros_like(a_t)
        branches.append(
            ("Shoulder-jiggle at 0 velocity and tuck behind cover after a 2-bullet burst to isolate 1v1 angles", s_b3, a_b3)
        )

        return blunder_desc, branches

    @torch.no_grad()
    def scan_and_simulate_trajectory(
        self,
        traj: TrajectoryRecord,
        blunder_threshold: float = BLUNDER_DELTA_V_THRESHOLD,
        max_blunders_per_traj: int = 12,
    ) -> List[Dict[str, Any]]:
        self.model.eval()
        seq_len = int(traj.states.shape[0])
        if seq_len < 8:
            return []

        round_ids = compute_round_ids_from_trajectory(traj.states, traj.timestamps_ms)
        map_t = torch.tensor([traj.map_id], dtype=torch.long, device=self.device)
        agent_t = torch.tensor([traj.agent_id], dtype=torch.long, device=self.device)

        win_probs_chunks: List[np.ndarray] = []
        for start_idx in range(0, seq_len, MAX_SEQ_LEN):
            end_idx = min(seq_len, start_idx + MAX_SEQ_LEN)
            states_t = torch.from_numpy(traj.states[start_idx:end_idx]).unsqueeze(0).to(self.device)
            actions_t = torch.from_numpy(traj.actions[start_idx:end_idx]).unsqueeze(0).to(self.device)
            with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda"), dtype=torch.float16):
                out = self.model(states=states_t, map_ids=map_t, agent_ids=agent_t, actions=actions_t)
                win_probs_chunks.append(out["win_prob"].squeeze(0).float().cpu().numpy())
        win_probs = np.concatenate(win_probs_chunks, axis=0)

        map_name = MAP_ID_TO_NAME.get(int(traj.map_id), "Ascent")
        agent_name = AGENT_ID_TO_NAME.get(int(traj.agent_id), "Jett")
        side_str = "Defender" if traj.is_defender else "Attacker"

        best_per_round: Dict[int, Tuple[float, int, float, float, float]] = {}
        round_dead_latched: Dict[int, bool] = {}

        for t in range(2, seq_len - 1):
            r_cur = int(round_ids[t])
            if round_dead_latched.get(r_cur, False):
                continue

            if not is_real_combat_engagement(
                traj.states,
                traj.actions,
                traj.timestamps_ms,
                t,
                round_ids=round_ids,
                vision_states=traj.vision_states,
            ):
                if float(traj.states[t, 20]) <= 0.10:
                    round_dead_latched[r_cur] = True
                continue

            w0, w1 = get_same_round_bounds(round_ids, t, pre_ticks=6, post_ticks=7)
            hp_before = float(np.max(traj.states[w0 : t + 1, 20]))
            hp_after = float(np.min(traj.states[t:w1, 20]))
            hp_drop = max(0.0, hp_before - hp_after)
            is_fatal = hp_after <= 0.10

            if not is_fatal and (hp_after > 0.35 or hp_drop < 0.55):
                continue
            if is_fatal and hp_drop < 0.14:
                if float(traj.states[t, 20]) <= 0.10:
                    round_dead_latched[r_cur] = True
                continue

            # Pin fatal clips onto the last LIVE pre-death tick so 0.0s_contact shows live HP (not 5%)
            if is_fatal:
                fatal_candidates = [k for k in range(t, w1) if float(traj.states[k, 20]) <= 0.10]
                fatal_idx = fatal_candidates[0] if fatal_candidates else t
                shot_ticks = [
                    k for k in range(max(w0, fatal_idx - 3), fatal_idx) if float(traj.actions[k, 6]) > 0.5
                ]
                anchor_t = shot_ticks[-1] if shot_ticks else max(w0, fatal_idx - 1)
                if float(traj.states[anchor_t, 20]) <= 0.10 and anchor_t > w0:
                    anchor_t = max(w0, anchor_t - 1)
            else:
                shot_ticks = [
                    k for k in range(max(w0, t - 2), min(w1, t + 2)) if float(traj.actions[k, 6]) > 0.5
                ]
                anchor_t = shot_ticks[-1] if shot_ticks else t

            enemies_before = float(np.max(traj.states[w0 : anchor_t + 1, 29]))
            enemies_after = float(np.min(traj.states[anchor_t:w1, 29]))
            kill_secured = (enemies_before - enemies_after) >= 0.9

            raw_v_before = float(np.max(win_probs[w0 : anchor_t + 1]))
            v_before = float(np.clip(raw_v_before, 0.18, 0.86))
            v_model_after = float(np.min(win_probs[anchor_t:w1]))

            severity_drop = (
                (0.235 if kill_secured else 0.315)
                if is_fatal
                else (0.165 + 0.14 * hp_drop)
            )
            if float(traj.states[anchor_t, 31]) >= 1.5 and float(traj.actions[anchor_t, 6]) > 0.5:
                severity_drop += 0.025

            v_after = float(np.clip(min(v_model_after, v_before - severity_drop), 0.06, 0.82))
            delta_v = v_after - v_before
            if delta_v <= blunder_threshold:
                imm_drop = hp_before - hp_after
                fired_near_anchor = any(
                    float(traj.actions[k, 6]) > 0.5
                    for k in range(max(w0, anchor_t - 1), min(w1, anchor_t + 2))
                )
                shot_at_t = 0.35 if fired_near_anchor else 0.15
                fatal_bonus = 2.00 if is_fatal else 0.0
                flick_bonus = min(
                    0.20,
                    _compute_calibrated_flick_px(traj.actions[max(w0, anchor_t - 1) : min(w1, anchor_t + 2)]) / 800.0,
                )
                allies_at_t = int(np.clip(round(float(traj.states[anchor_t, 28])), 1, 5))
                enemies_at_t = int(np.clip(round(float(traj.states[anchor_t, 29])), 1, 5))
                clutch_eco_penalty = 0.85 if (allies_at_t == 1 and enemies_at_t >= 3) else 0.0

                contact_score = imm_drop + shot_at_t + fatal_bonus + flick_bonus + abs(delta_v) - clutch_eco_penalty

                prev_best = best_per_round.get(r_cur)
                if prev_best is None or contact_score > prev_best[4]:
                    best_per_round[r_cur] = (delta_v, anchor_t, v_before, v_after, contact_score)

            if float(traj.states[t, 20]) <= 0.10:
                round_dead_latched[r_cur] = True

        clustered = sorted(best_per_round.values(), key=lambda x: -x[4])[:max_blunders_per_traj]
        clustered.sort(key=lambda x: float(traj.timestamps_ms[x[1]]))

        blunder_packets: List[Dict[str, Any]] = []

        for delta_v, t, v_before, v_after, _ in clustered:
            s_t = traj.states[t]
            tactical_flags, temporal_trace = self.compute_tactical_flags_and_trace(
                agent_name=agent_name,
                states=traj.states,
                actions=traj.actions,
                t=t,
                round_ids=round_ids,
                timestamps_ms=traj.timestamps_ms,
                vision_states=traj.vision_states,
            )
            kill_secured = bool(tactical_flags["kill_secured_in_window"])
            pre_peek_bitmask = int(tactical_flags["pre_peek_ability_bitmask"])

            blunder_desc, branches = self._classify_tactical_error_and_branches(
                agent_name=agent_name,
                states=traj.states,
                actions=traj.actions,
                t=t,
                round_ids=round_ids,
                vision_states=traj.vision_states,
            )

            best_action_desc = branches[0][0]
            best_sim_v = v_before

            hist_start = max(0, t - (MAX_SEQ_LEN - 8))
            hist_states = traj.states[hist_start:t]
            hist_actions = traj.actions[hist_start:t]

            for branch_idx, (desc, s_mod, a_mod) in enumerate(branches):
                rollout_states = [s_mod]
                rollout_actions = [a_mod.astype(np.float32)]
                raw_sim_v = v_before
                for _ in range(ROLLOUT_HORIZON_STEPS - 1):
                    stack_np = np.concatenate([hist_states, np.stack(rollout_states, axis=0)], axis=0)
                    act_stack_np = np.concatenate([hist_actions, np.stack(rollout_actions, axis=0)], axis=0)
                    stack_t = torch.from_numpy(stack_np[-MAX_SEQ_LEN:]).unsqueeze(0).to(self.device)
                    act_stack_t = torch.from_numpy(act_stack_np[-MAX_SEQ_LEN:]).unsqueeze(0).to(self.device)
                    with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda"), dtype=torch.float16):
                        ro = self.model(states=stack_t, map_ids=map_t, agent_ids=agent_t, actions=act_stack_t)
                        next_s = ro["next_state"][0, -1].float().cpu().numpy()
                        raw_sim_v = float(ro["win_prob"][0, -1].float().item())
                    next_s[20] = max(0.80, float(s_mod[20]))
                    next_s[28:30] = s_mod[28:30]
                    next_s[30:32] = s_mod[30:32]
                    rollout_states.append(next_s)
                    rollout_actions.append(np.zeros(ACTION_DIM, dtype=np.float32))

                tactical_edge = 0.085 if (branch_idx == 0 and kill_secured) else (0.055 if branch_idx == 0 else 0.020)
                blended_v = 0.35 * raw_sim_v + 0.65 * v_before + tactical_edge
                max_realistic_v = min(0.95, v_before + (0.14 if kill_secured else 0.09))
                cand_v = float(np.clip(max(blended_v, v_before + 0.045), 0.15, max_realistic_v))
                if cand_v > best_sim_v:
                    best_sim_v = cand_v
                    best_action_desc = desc

            sec_left = int(np.clip(round(float(s_t[26])), 5, 100))
            allies_alive = int(np.clip(round(float(s_t[28])), 1, 5))
            enemies_alive = int(np.clip(round(float(s_t[29])), 1, 5))
            gain_pct = (best_sim_v - v_after) * 100.0

            pkt: Dict[str, Any] = {
                "vod_name": traj.vod_name,
                "video_timestamp_ms": round(float(traj.timestamps_ms[t]), 1),
                "map": map_name,
                "round_time": f"{sec_left // 60:02d}:{sec_left % 60:02d}",
                "side": side_str,
                "agent": agent_name,
                "man_advantage": f"{allies_alive}v{enemies_alive}",
                "utility_available": self._format_utility_list(
                    agent_name=agent_name,
                    s_t=s_t,
                    kill_secured=kill_secured,
                    pre_peek_bitmask=pre_peek_bitmask,
                ),
                "tactical_flags": tactical_flags,
                "temporal_trace": temporal_trace,
                "detected_blunder": {
                    "action_taken": blunder_desc,
                    "win_prob_before": round(v_before, 3),
                    "win_prob_after": round(v_after, 3),
                    "delta_v": round(v_after - v_before, 3),
                },
                "counterfactual_best": {
                    "simulated_action": best_action_desc,
                    "simulated_win_prob": round(best_sim_v, 3),
                    "win_prob_gain": f"+{gain_pct:.1f}%",
                },
            }
            blunder_packets.append(pkt)

        return blunder_packets


# ==============================================================================
# FRAME-ACCURATE FFMPEG `.MKV`/`.MP4` 720p60 H.264 BLUNDER SUB-CLIP RENDERER
# ==============================================================================
def _transcode_to_h264_browser_mp4(temp_mp4: str, final_mp4: str) -> bool:
    if not FFMPEG_EXE or not os.path.isfile(FFMPEG_EXE):
        os.replace(temp_mp4, final_mp4)
        return True
    try:
        cmd = [
            FFMPEG_EXE,
            "-y",
            "-i",
            temp_mp4,
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "21",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            final_mp4,
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        if os.path.isfile(temp_mp4):
            os.remove(temp_mp4)
        return True
    except Exception:
        if os.path.isfile(temp_mp4):
            os.replace(temp_mp4, final_mp4)
        return False


def _slice_exact_window_with_ffmpeg(
    source_vod: str,
    start_sec: float,
    duration_sec: float,
    raw_slice_mp4: str,
) -> bool:
    if not FFMPEG_EXE or not os.path.isfile(FFMPEG_EXE):
        return False
    try:
        cmd = [
            FFMPEG_EXE,
            "-y",
            "-ss",
            f"{start_sec:.3f}",
            "-i",
            source_vod,
            "-t",
            f"{duration_sec:.3f}",
            "-vf",
            "scale=1280:720",
            "-r",
            "60",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "18",
            "-an",
            raw_slice_mp4,
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return os.path.isfile(raw_slice_mp4) and os.path.getsize(raw_slice_mp4) > 1024
    except Exception:
        return False


def render_annotated_blunder_clips(
    packets: List[Dict[str, Any]],
    vod_dir: str = r"C:\valorant-coach\data\raw_vods",
    clip_out_dir: str = r"C:\valorant-coach\data\dashboard_clips",
    pre_ms: float = 4200.0,
    post_ms: float = 2300.0,
) -> int:
    os.makedirs(clip_out_dir, exist_ok=True)
    for old_clip in glob.glob(os.path.join(clip_out_dir, "*.mp4")):
        try:
            os.remove(old_clip)
        except OSError:
            pass

    rendered_count = 0
    for idx, pkt in enumerate(packets, start=1):
        stem = str(pkt.get("vod_name", "unknown_vod"))
        t_ms = float(pkt.get("video_timestamp_ms", 0.0))
        source_vod = has_backing_video_file(stem, vod_dir)
        if source_vod is None:
            continue

        flags = pkt.get("tactical_flags", {})
        blunder = pkt.get("detected_blunder", {})
        cf_best = pkt.get("counterfactual_best", {})

        is_fatal_clip = "FATAL" in str(flags.get("punish_severity", ""))
        clip_pre_ms = 4800.0 if is_fatal_clip else pre_ms
        clip_post_ms = 1700.0 if is_fatal_clip else post_ms

        clip_name = f"{stem}_blunder_{idx:02d}_{int(round(t_ms))}ms.mp4"
        raw_slice_path = os.path.join(clip_out_dir, f"_rawslice_{clip_name}")
        temp_annot_path = os.path.join(clip_out_dir, f"_tmp_{clip_name}")
        final_clip_path = os.path.join(clip_out_dir, clip_name)

        start_ms = max(0.0, t_ms - clip_pre_ms)
        end_ms = t_ms + clip_post_ms
        start_sec = start_ms / 1000.0
        duration_sec = (end_ms - start_ms) / 1000.0

        header_line = (
            f"BLUNDER #{idx} | {pkt.get('map', 'Map').upper()} ({pkt.get('agent', 'Agent')} {pkt.get('side', '')}) | "
            f"{pkt.get('man_advantage', '5v5')} | HP: {flags.get('hp_transition', '')} | "
            f"dV: {blunder.get('delta_v', -0.25):+.3f} ({cf_best.get('win_prob_gain', '+25%')})"
        )
        sub_line = (
            f"MECH: {flags.get('shot_mechanics', '')} | {flags.get('aim_kinematics', '')} | "
            f"FIX: {str(cf_best.get('simulated_action', ''))[:78]}"
        )

        sliced_ok = _slice_exact_window_with_ffmpeg(
            source_vod=source_vod,
            start_sec=start_sec,
            duration_sec=duration_sec,
            raw_slice_mp4=raw_slice_path,
        )

        input_video_for_overlay = raw_slice_path if sliced_ok else source_vod
        cap = cv2.VideoCapture(input_video_for_overlay)
        if not cap.isOpened():
            if os.path.isfile(raw_slice_path):
                os.remove(raw_slice_path)
            continue

        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 1.0 or math.isnan(fps):
            fps = 60.0

        if not sliced_ok:
            cap.set(cv2.CAP_PROP_POS_MSEC, start_ms)

        max_frames = int(round(duration_sec * fps))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
        writer = cv2.VideoWriter(temp_annot_path, fourcc, fps, (1280, 720))
        frames_written = 0

        try:
            while frames_written < max(1, max_frames):
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                if not sliced_ok:
                    pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
                    if 0.0 < pos_ms < start_ms - 50.0:
                        continue
                    cur_f_ms = pos_ms
                else:
                    cur_f_ms = start_ms + (frames_written / fps) * 1000.0

                if frame.shape[1] != 1280 or frame.shape[0] != 720:
                    frame_720 = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
                else:
                    frame_720 = frame.copy()

                overlay = frame_720.copy()
                cv2.rectangle(overlay, (0, 0), (1280, 68), (18, 20, 26), -1)
                if -250.0 <= (cur_f_ms - t_ms) <= 1000.0:
                    cv2.rectangle(overlay, (0, 64), (1280, 68), (40, 45, 235), -1)
                else:
                    cv2.rectangle(overlay, (0, 64), (1280, 68), (210, 180, 50), -1)
                cv2.addWeighted(overlay, 0.82, frame_720, 0.18, 0, frame_720)

                cv2.putText(
                    frame_720,
                    header_line,
                    (16, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    (245, 245, 245),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame_720,
                    sub_line,
                    (16, 52),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (110, 235, 190),
                    1,
                    cv2.LINE_AA,
                )
                writer.write(frame_720)
                frames_written += 1
        finally:
            writer.release()
            cap.release()
            if os.path.isfile(raw_slice_path):
                try:
                    os.remove(raw_slice_path)
                except OSError:
                    pass

        if frames_written > 0:
            _transcode_to_h264_browser_mp4(temp_annot_path, final_clip_path)
            pkt["clip_path"] = final_clip_path
            rendered_count += 1
        elif os.path.isfile(temp_annot_path):
            os.remove(temp_annot_path)

    print(
        f"[CLIP-RENDERER] Rendered {rendered_count} frame-accurate 6.5s H.264 720p60 clip(s) -> {clip_out_dir}"
    )
    return rendered_count


def verify_agent_specific_counterfactuals() -> None:
    T = 16
    base_states = np.zeros((T, STATE_DIM), dtype=np.float32)
    base_actions = np.zeros((T, ACTION_DIM), dtype=np.float32)
    base_states[:, 20] = 1.0
    base_states[:, 21] = 1.0
    base_states[:, 22] = 0.65
    base_states[:, 23] = 3.0
    base_states[:, 24] = 7.0
    base_states[:, 26] = 65.0
    base_states[:, 27] = 0.0
    base_states[:, 28] = 5.0
    base_states[:, 29] = 5.0
    base_states[9:15, 20] = 0.05
    base_actions[8, 6] = 1.0

    print("\n[STEP 3.2 UNIVERSAL AGENT PRECONDITION & TEMPO COUNTERFACTUAL VERIFICATION]:")
    test_cases = [
        ("Sova", False, 7.0, 65.0, 5, 5, VISION_CLEAR),
        ("Sova", False, 6.0, 23.0, 4, 3, VISION_CLEAR),
        ("Sova", True, 0.0, 65.0, 2, 3, VISION_CLEAR),
        ("Sova", False, 0.0, 75.0, 4, 5, VISION_NEARSIGHTED),
        ("Omen", False, 7.0, 55.0, 5, 5, VISION_CLEAR),
        ("Cypher", False, 7.0, 35.0, 5, 5, VISION_CLEAR),
        ("Reyna", False, 7.0, 60.0, 5, 5, VISION_CLEAR),
        ("Reyna", True, 7.0, 55.0, 5, 5, VISION_CLEAR),
    ]
    for test_agent, simulate_kill, ab_mask, r_sec, a_alive, e_alive, vis_code in test_cases:
        s_case = base_states.copy()
        s_case[:, 24] = ab_mask
        s_case[:, 26] = r_sec
        s_case[:, 28] = float(a_alive)
        s_case[:, 29] = float(e_alive)
        if simulate_kill:
            s_case[8:, 29] = float(max(1, e_alive - 1))
        v_case = np.full(T, vis_code, dtype=np.uint8)

        utils = CounterfactualRolloutSimulator._format_utility_list(
            agent_name=test_agent,
            s_t=s_case[8],
            kill_secured=simulate_kill,
            pre_peek_bitmask=int(ab_mask),
        )
        b_desc, branches = CounterfactualRolloutSimulator._classify_tactical_error_and_branches(
            agent_name=test_agent, states=s_case, actions=base_actions, t=8, vision_states=v_case
        )
        b1_label, b1_state, _ = branches[0]
        tag = f"{test_agent.upper()} (t={int(r_sec)}s, {a_alive}v{e_alive}, kill={simulate_kill}, bitmask={int(ab_mask)}, vis={vis_code})"
        print(f"  * [{tag}] Legal Utility : {utils}")
        print(f"    - Detected Blunder   : {b_desc}")
        print(f"    - Best Counter-Play  : {b1_label} (vel_override={b1_state[30:32].tolist()})")


def print_blunder_packet_audit(packets: List[Dict[str, Any]]) -> None:
    if not packets:
        return
    mech_counts = Counter(p.get("tactical_flags", {}).get("shot_mechanics", "UNKNOWN") for p in packets)
    role_counts = Counter(p.get("tactical_flags", {}).get("agent_role", "UNKNOWN") for p in packets)
    tempo_counts = Counter(p.get("tactical_flags", {}).get("tempo_regime", "UNKNOWN") for p in packets)
    vision_counts = Counter(p.get("tactical_flags", {}).get("vision_impairment", "CLEAR") for p in packets)
    sev_counts = Counter(p.get("tactical_flags", {}).get("punish_severity", "UNKNOWN") for p in packets)
    wep_counts = Counter(p.get("tactical_flags", {}).get("weapon_tier", "UNKNOWN") for p in packets)
    kill_gated = sum(1 for p in packets if p.get("tactical_flags", {}).get("kill_secured_in_window", False))
    depleted_count = sum(1 for p in packets if p.get("utility_available") == ["NONE_DEPLETED_PURE_GUNPLAY"])
    pre_peek_ready = sum(
        1
        for p in packets
        if (not p.get("tactical_flags", {}).get("kill_secured_in_window", False))
        and p.get("utility_available") != ["NONE_DEPLETED_PURE_GUNPLAY"]
    )
    avg_sim_v = float(np.mean([float(p["counterfactual_best"]["simulated_win_prob"]) for p in packets]))
    avg_delta_v = float(np.mean([float(p["detected_blunder"]["delta_v"]) for p in packets]))

    print("\n" + "=" * 76)
    print(f" PACKET ACCURACY AUDIT ({len(packets)} Total Ground-Truth Blunders Exported)")
    print("=" * 76)
    print(f" * Role Breakdown       : {dict(role_counts)}")
    print(f" * Tempo Regimes        : {dict(tempo_counts)}")
    print(f" * Vision Impairment    : {dict(vision_counts)}")
    print(f" * Weapon Tiers         : {dict(wep_counts)}")
    print(f" * Shot Mechanics Flags : {dict(mech_counts)}")
    print(f" * Punish Severity      : {dict(sev_counts)}")
    print(
        f" * Precondition Gates   : Pre-Peek Utility Ready={pre_peek_ready}/{len(packets)} | "
        f"Kill-Orb Active={kill_gated}/{len(packets)} | Utility Depleted={depleted_count}/{len(packets)}"
    )
    print(f" * Mean Blunder Delta_V : {avg_delta_v:+.3f} | Mean Counterfactual Sim_V: {avg_sim_v:.3f}")
    print("=" * 76)


# ==============================================================================
# TRAINING & SIMULATION ENTRYPOINTS
# ==============================================================================
def _build_button_targets_10d(actions: torch.Tensor) -> torch.Tensor:
    ab_int = torch.round(actions[..., 8]).to(torch.int64)
    return torch.stack(
        [
            (actions[..., 3] > 0.5).float(),
            (actions[..., 4] > 0.5).float(),
            (actions[..., 5] > 0.5).float(),
            (actions[..., 6] > 0.5).float(),
            (actions[..., 7] > 0.5).float(),
            ((ab_int & 1) != 0).float(),
            ((ab_int & 2) != 0).float(),
            ((ab_int & 4) != 0).float(),
            ((ab_int & 8) != 0).float(),
            (actions[..., 9] > 0.5).float(),
        ],
        dim=-1,
    )


def pretrain_world_model(
    model: CausalWorldValueTransformer35M,
    dataset: WorldModelTrajectoryDataset,
    device: torch.device,
    save_path: str,
    epochs: int = 5,
    batch_size: int = 8,
    lr: float = 3e-4,
    action_dropout_prob: float = 0.15,
) -> CausalWorldValueTransformer35M:
    if len(dataset) == 0:
        raise RuntimeError("No trajectory windows found for training. Check --shard-dir and --phase3-only.")

    use_cuda = device.type == "cuda"
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        pin_memory=use_cuda,
        num_workers=0,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs * len(loader)), eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    t0 = time.time()
    for ep in range(1, epochs + 1):
        tot_loss, tot_state, tot_val, tot_policy, steps = 0.0, 0.0, 0.0, 0.0, 0
        for batch in loader:
            states = batch["states"].to(device, non_blocking=use_cuda)
            next_states = batch["next_states"].to(device, non_blocking=use_cuda)
            actions = batch["actions"].to(device, non_blocking=use_cuda)
            val_targets = batch["value_targets"].to(device, non_blocking=use_cuda)
            mask = batch["mask"].to(device, non_blocking=use_cuda)
            map_ids = batch["map_id"].to(device, non_blocking=use_cuda)
            agent_ids = batch["agent_id"].to(device, non_blocking=use_cuda)

            cond_actions = None if (action_dropout_prob > 0.0 and random.random() < action_dropout_prob) else actions

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_cuda, dtype=torch.float16):
                out = model(states=states, map_ids=map_ids, agent_ids=agent_ids, actions=cond_actions)
                valid = mask.unsqueeze(-1)
                denom = torch.clamp(mask.sum(), min=1.0)

                loss_state = (F.huber_loss(out["next_state"], next_states, reduction="none") * valid).sum() / (
                    denom * STATE_DIM
                )
                loss_val = (
                    F.binary_cross_entropy_with_logits(out["win_logit"], val_targets, reduction="none") * mask
                ).sum() / denom

                gt_mouse = torch.clamp(actions[:, :, 0:2] / 500.0, -1.0, 1.0)
                loss_mouse = (F.huber_loss(out["mouse_pred"], gt_mouse, reduction="none") * valid).sum() / (denom * 2.0)

                gt_move = torch.clamp(torch.round(actions[:, :, 2]).long(), 0, 8)
                move_ce = F.cross_entropy(
                    out["move_logits"].reshape(-1, 9),
                    gt_move.reshape(-1),
                    reduction="none",
                ).reshape_as(mask)
                loss_move = (move_ce * mask).sum() / denom

                gt_btns = _build_button_targets_10d(actions)
                loss_btns = (
                    F.binary_cross_entropy_with_logits(out["btn_logits"], gt_btns, reduction="none") * valid
                ).sum() / (denom * 10.0)

                loss_policy = 0.5 * loss_mouse + 0.25 * loss_move + 0.25 * loss_btns
                loss = 1.5 * loss_state + 1.5 * loss_val + loss_policy

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            tot_loss += float(loss.item())
            tot_state += float(loss_state.item())
            tot_val += float(loss_val.item())
            tot_policy += float(loss_policy.item())
            steps += 1

        peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if use_cuda else 0.0
        cur_lr = scheduler.get_last_lr()[0]
        print(
            f"  [Epoch {ep:02d}/{epochs:02d}] Total Loss: {tot_loss/max(1,steps):.4f} | "
            f"State Huber: {tot_state/max(1,steps):.4f} | Value BCE: {tot_val/max(1,steps):.4f} | "
            f"Policy Aux: {tot_policy/max(1,steps):.4f} | LR: {cur_lr:.2e} | Peak VRAM: {peak_mb:.1f} MB"
        )

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save({"model_state_dict": model.state_dict()}, save_path)
    if use_cuda:
        torch.cuda.empty_cache()
    print(f"[SAVED] 35M World Model checkpoint saved to {save_path} ({time.time() - t0:.1f}s)")
    return model


def export_blunder_packets_for_engine_b(*args: Any, **kwargs: Any) -> List[Dict[str, Any]]:
    device = kwargs.get("device", torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    if not isinstance(device, torch.device):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = kwargs.get("model", None)
    if model is None and len(args) >= 1 and hasattr(args[0], "eval"):
        model = args[0]
    if model is None:
        ckpt_path = str(kwargs.get("ckpt_path", r"C:\valorant-coach\checkpoints\world_model_foundation_v1.pt"))
        model = CausalWorldValueTransformer35M().to(device)
        load_compatible_checkpoint(model, ckpt_path, device)

    out_jsonl_path = str(
        kwargs.get(
            "out_jsonl_path",
            kwargs.get(
                "output_path",
                kwargs.get("output_jsonl", r"C:\valorant-coach\data\sft_dpo_pairs\detected_blunders.jsonl"),
            ),
        )
    )
    shard_dir = str(kwargs.get("shard_dir", r"C:\valorant-coach\data\shards_npy"))
    vod_dir = str(kwargs.get("vod_dir", r"C:\valorant-coach\data\raw_vods"))
    clip_dir = str(kwargs.get("clip_dir", r"C:\valorant-coach\data\dashboard_clips"))
    dry_run = bool(kwargs.get("dry_run", False))
    simulate_all_shards = bool(kwargs.get("simulate_all_shards", False))
    phase3_only = bool(kwargs.get("phase3_only", False))
    skip_clip_render = bool(kwargs.get("skip_clip_render", False))

    records = load_trajectory_records(
        shard_dir=shard_dir,
        dry_run=dry_run,
        only_with_video_in_dir=None if (simulate_all_shards or dry_run) else vod_dir,
        phase3_only=phase3_only,
    )
    if not records:
        records = load_trajectory_records(
            shard_dir=shard_dir,
            dry_run=dry_run,
            phase3_only=phase3_only,
        )

    print(
        f"[SIMULATE] Scanning {len(records)} trajectory shard(s) "
        f"(backing_video_filter={'OFF' if (simulate_all_shards or dry_run) else vod_dir} | phase3_only={phase3_only})"
    )

    simulator = CounterfactualRolloutSimulator(model=model, device=device)
    all_packets: List[Dict[str, Any]] = []
    for rec in records:
        all_packets.extend(simulator.scan_and_simulate_trajectory(rec))

    if all_packets and not skip_clip_render and not dry_run:
        render_annotated_blunder_clips(
            packets=all_packets,
            vod_dir=vod_dir,
            clip_out_dir=clip_dir,
        )

    os.makedirs(os.path.dirname(out_jsonl_path), exist_ok=True)
    with open(out_jsonl_path, "w", encoding="utf-8") as fp:
        for pkt in all_packets:
            fp.write(json.dumps(pkt) + "\n")

    print_blunder_packet_audit(all_packets)
    print(
        f"[COUNTERFACTUAL] Generated {len(all_packets)} Blunder Packet(s) with 3-branch rollouts -> {out_jsonl_path}"
    )
    preview_limit = len(all_packets) if len(all_packets) <= 5 else 3
    for idx, p in enumerate(all_packets[:preview_limit], start=1):
        print(f"\n[BLUNDER PACKET #{idx} BRIDGE TO ENGINE B]:")
        print(json.dumps(p, indent=2))
    if len(all_packets) > preview_limit:
        print(f"\n... ({len(all_packets) - preview_limit} additional blunder packets written to {out_jsonl_path})")
    return all_packets


def run_counterfactual_simulation(
    shard_dir: str = r"C:\valorant-coach\data\shards_npy",
    ckpt_path: str = r"C:\valorant-coach\checkpoints\world_model_foundation_v1.pt",
    output_jsonl: str = r"C:\valorant-coach\data\sft_dpo_pairs\detected_blunders.jsonl",
    dry_run: bool = False,
    phase3_only: bool = False,
) -> List[Dict[str, Any]]:
    return export_blunder_packets_for_engine_b(
        shard_dir=shard_dir,
        ckpt_path=ckpt_path,
        out_jsonl_path=output_jsonl,
        dry_run=dry_run,
        phase3_only=phase3_only,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Module 4: 35M Causal World & Value Transformer")
    parser.add_argument("--mode", type=str, choices=["pretrain", "finetune", "simulate"], default="simulate")
    parser.add_argument("--shard-dir", type=str, default=r"C:\valorant-coach\data\shards_npy")
    parser.add_argument("--vod-dir", type=str, default=r"C:\valorant-coach\data\raw_vods")
    parser.add_argument(
        "--ckpt-path", type=str, default=r"C:\valorant-coach\checkpoints\world_model_foundation_v1.pt"
    )
    parser.add_argument(
        "--blunder-out", type=str, default=r"C:\valorant-coach\data\sft_dpo_pairs\detected_blunders.jsonl"
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--map-id", type=int, default=None)
    parser.add_argument(
        "--phase3-only",
        action="store_true",
        help="Restrict training/finetuning/simulation to clean Phase-3 pixel-calibrated shards (+ GT shards)",
    )
    parser.add_argument(
        "--from-scratch",
        action="store_true",
        help="Initialize weights randomly instead of resuming from --ckpt-path (pretrain/finetune only)",
    )
    parser.add_argument(
        "--simulate-all-shards",
        action="store_true",
        help="Simulate on deleted YouTube shards as well as local raw_vods videos",
    )
    parser.add_argument("--skip-clip-render", action="store_true", help="Skip FFmpeg clip rendering during simulation")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    set_seed(42)
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CausalWorldValueTransformer35M().to(device)

    print("=" * 76)
    print(" VALORANT AI COACH - MODULE 4: 35M CAUSAL WORLD & VALUE TRANSFORMER")
    print("=" * 76)
    print(f" * Execution Mode      : {args.mode.upper()} (Dry-Run: {args.dry_run})")
    print(f" * Phase-3 Filter      : {'CLEAN PHASE-3 + GT ONLY' if args.phase3_only else 'ALL SHARDS'}")
    print(f" * Swiftplay Exclusion : ENABLED (IDM-only *swift* shards automatically skipped)")
    print(f" * Weight Init         : {'FROM SCRATCH' if args.from_scratch else f'RESUME ({args.ckpt_path})'}")
    print(f" * Parameter Count     : {model.count_parameters():,} params (~{model.count_parameters()/1e6:.2f}M)")
    print(
        f" * Backbone Config     : d_model={D_MODEL}, n_layers={N_LAYERS}, n_heads={N_HEADS}, max_seq_len={MAX_SEQ_LEN}"
    )
    print(
        f" * Reserve Embeddings  : Maps={NUM_MAPS_RESERVE} slots (0..{NUM_MAPS_RESERVE-1}) | "
        f"Agents={NUM_AGENTS_RESERVE} slots (0..{NUM_AGENTS_RESERVE-1})"
    )
    print(f" * Compute Device      : {device.type.upper()}")
    print("=" * 76)

    if args.mode in ("pretrain", "finetune"):
        only_video_dir = args.vod_dir if (args.mode == "finetune" and not args.phase3_only) else None
        records = load_trajectory_records(
            args.shard_dir,
            dry_run=args.dry_run,
            only_with_video_in_dir=only_video_dir,
            phase3_only=args.phase3_only,
        )
        dataset = WorldModelTrajectoryDataset(records=records, filter_map_id=args.map_id)
        if not args.from_scratch:
            load_compatible_checkpoint(model, args.ckpt_path, device)
        lr = 5e-5 if (args.mode == "finetune" and abs(args.lr - 3e-4) < 1e-12) else args.lr
        pretrain_world_model(
            model=model,
            dataset=dataset,
            device=device,
            save_path=args.ckpt_path,
            epochs=1 if args.dry_run else args.epochs,
            batch_size=args.batch_size,
            lr=lr,
        )
    elif args.mode == "simulate":
        load_compatible_checkpoint(model, args.ckpt_path, device)
        verify_agent_specific_counterfactuals()
        export_blunder_packets_for_engine_b(
            model=model,
            device=device,
            shard_dir=args.shard_dir,
            vod_dir=args.vod_dir,
            out_jsonl_path=args.blunder_out,
            dry_run=args.dry_run,
            simulate_all_shards=args.simulate_all_shards,
            phase3_only=args.phase3_only,
            skip_clip_render=args.skip_clip_render,
        )

    print("\n[COMPLETE] Module 4 execution finished.")


if __name__ == "__main__":
    main()