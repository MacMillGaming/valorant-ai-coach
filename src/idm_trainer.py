#!/usr/bin/env python3
r"""
Module 3: Inverse Dynamics Model (IDM) Trainer & Hybrid Pseudo-Action Labeler (Engine A - Stage 2)
Target Environment: PC #2 (Intel i7-12700H | 16 GB RAM | RTX 3060 6GB VRAM | venv_pc2)
VRAM Footprint: ~380 MB in FP16 mixed precision (strictly under the 5.0 GB ceiling).

Features:
- Shard-Level Train/Validation Split (`--val-ratio 0.2`): Holds out complete GT matches when
  2+ GT shards exist (zero temporal window leakage), tracks unseen-match Mouse MAE & WASD Acc,
  and saves the best validation checkpoint.
- Safe `--relabel-all` + `--phase3-only`: Never compounds old-IDM mouse blends on already
  pseudo-labeled shards while keeping the calibrated 65/35 VisualActionTracker + IDM fusion
  on freshly extracted Phase-3 shards.

Locked Schema Contract:
- `s_t[30]`: Player movement velocity magnitude (`0.0` stationary, `0.45` walk, `0.90` run)
- `s_t[31]`: Discrete movement speed state (`0.0` stationary, `1.0` walk, `2.0` run)
- `a_t[0:10]`: `[dx, dy, move_dir(0..8), jump, crouch, walk, lmb, rmb, ability_mask(1|2|4|8), reload]`
"""

import argparse
import glob
import json
import os
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# ==============================================================================
# LOCKED SCHEMA CONSTANTS
# ==============================================================================
STATE_DIM: int = 32
ACTION_DIM: int = 10  # [dx, dy, move_dir(0..8), jump, crouch, walk, lmb, rmb, ability_mask(0..15), reload]
TEMPORAL_RADIUS: int = 2
TEMPORAL_FRAMES: int = 2 * TEMPORAL_RADIUS + 1  # 5 frames: t-2, t-1, t, t+1, t+2
CROP_SIZE: int = 96
MAX_MOUSE_DELTA_PX: float = 500.0
NUM_MOVE_CLASSES: int = 9
NUM_BINARY_BUTTONS: int = 10  # [jump, crouch, walk, lmb, rmb, c, q, e, x, reload]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==============================================================================
# ACTION ENCODING / DECODING & HYBRID VISUAL-IDM FUSION HELPERS
# ==============================================================================
def unpack_action_targets(
    raw_action: np.ndarray,
) -> Tuple[np.ndarray, int, np.ndarray]:
    dx = float(raw_action[0])
    dy = float(raw_action[1])
    if abs(dx) >= 475.0 and abs(dy) >= 475.0:
        dx, dy = 0.0, 0.0

    dx_norm = float(np.clip(dx / MAX_MOUSE_DELTA_PX, -1.0, 1.0))
    dy_norm = float(np.clip(dy / MAX_MOUSE_DELTA_PX, -1.0, 1.0))
    mouse_target = np.array([dx_norm, dy_norm], dtype=np.float32)

    move_class = int(np.clip(round(float(raw_action[2])), 0, NUM_MOVE_CLASSES - 1))
    ability_mask = int(round(float(raw_action[8])))

    button_targets = np.array(
        [
            1.0 if raw_action[3] > 0.5 else 0.0,           # jump (space)
            1.0 if raw_action[4] > 0.5 else 0.0,           # crouch (ctrl)
            1.0 if raw_action[5] > 0.5 else 0.0,           # walk (shift)
            1.0 if raw_action[6] > 0.5 else 0.0,           # lmb
            1.0 if raw_action[7] > 0.5 else 0.0,           # rmb
            1.0 if (ability_mask & 1) != 0 else 0.0,       # ability C
            1.0 if (ability_mask & 2) != 0 else 0.0,       # ability Q
            1.0 if (ability_mask & 4) != 0 else 0.0,       # ability E
            1.0 if (ability_mask & 8) != 0 else 0.0,       # ult X
            1.0 if raw_action[9] > 0.5 else 0.0,           # reload R
        ],
        dtype=np.float32,
    )
    return mouse_target, move_class, button_targets


def pack_predictions_to_action_and_micro(
    mouse_pred: np.ndarray,
    move_class: int,
    button_probs: np.ndarray,
    existing_visual_action: Optional[np.ndarray] = None,
    state_row: Optional[np.ndarray] = None,
    crop_recoil_delta: float = 0.0,
    trust_minimap_movement: bool = True,
    blend_existing_mouse: bool = True,
) -> Tuple[np.ndarray, float, float]:
    """
    Converts IDM network predictions + existing `VisualActionTracker` signals into the
    locked 10-float action vector `a_t` and locked `s_t[30:32]` movement floats.
    Strictly gates IDM-only `LMB` (`a_t[6]`) on high-confidence recoil/muzzle motion
    (`prob >= 0.72` and `crop_recoil_delta >= 4.5`) while preserving verified ammo-drop shots.
    """
    dx_idm = float(np.clip(mouse_pred[0] * MAX_MOUSE_DELTA_PX, -MAX_MOUSE_DELTA_PX, MAX_MOUSE_DELTA_PX))
    dy_idm = float(np.clip(mouse_pred[1] * MAX_MOUSE_DELTA_PX, -MAX_MOUSE_DELTA_PX, MAX_MOUSE_DELTA_PX))

    if (
        blend_existing_mouse
        and existing_visual_action is not None
        and (abs(float(existing_visual_action[0])) > 1.0 or abs(float(existing_visual_action[1])) > 1.0)
    ):
        dx_px = 0.65 * float(existing_visual_action[0]) + 0.35 * dx_idm
        dy_px = 0.65 * float(existing_visual_action[1]) + 0.35 * dy_idm
    else:
        dx_px = dx_idm
        dy_px = dy_idm

    dx_px = float(np.clip(dx_px, -MAX_MOUSE_DELTA_PX, MAX_MOUSE_DELTA_PX))
    dy_px = float(np.clip(dy_px, -MAX_MOUSE_DELTA_PX, MAX_MOUSE_DELTA_PX))

    # High-specificity thresholds compensating for pos_weight during training
    jump_on = 1.0 if button_probs[0] >= 0.65 else 0.0
    crouch_on = 1.0 if button_probs[1] >= 0.62 else 0.0
    walk_on = 1.0 if button_probs[2] >= 0.58 else 0.0
    lmb_on = 1.0 if (button_probs[3] >= 0.72 and crop_recoil_delta >= 4.5) else 0.0
    rmb_on = 1.0 if button_probs[4] >= 0.68 else 0.0
    reload_on = 1.0 if button_probs[9] >= 0.70 else 0.0

    # Trust VisualActionTracker ammo-digit transition when present (unless shard was flooded >55%)
    if existing_visual_action is not None:
        if float(existing_visual_action[6]) > 0.5:
            lmb_on = 1.0
        if float(existing_visual_action[5]) > 0.5:
            walk_on = 1.0

    gun_equipped = True
    hud_ability_mask = 15
    if state_row is not None:
        gun_equipped = float(state_row[23]) >= 1.0
        hud_ability_mask = int(round(float(state_row[24])))

    if not gun_equipped:
        lmb_on = 0.0
        rmb_on = 0.0

    ability_mask = (
        (1 if (button_probs[5] >= 0.68 and (hud_ability_mask & 1) != 0) else 0)
        | (2 if (button_probs[6] >= 0.68 and (hud_ability_mask & 2) != 0) else 0)
        | (4 if (button_probs[7] >= 0.68 and (hud_ability_mask & 4) != 0) else 0)
        | (8 if (button_probs[8] >= 0.72 and (hud_ability_mask & 8) != 0) else 0)
    )

    # Preserve minimap-verified movement state when minimap tracking is active;
    # on covered-minimap / 4:3 VODs (`trust_minimap_movement=False`), let IDM infer WASD directly.
    if state_row is not None and trust_minimap_movement:
        vis_move_state = int(round(float(state_row[31])))
        if vis_move_state == 0 and crop_recoil_delta < 5.5:
            move_class = 0
        elif vis_move_state == 2 and move_class == 0:
            move_class = 1

    if move_class == 0 and jump_on < 0.5:
        vel_mag = 0.0
        move_speed_state = 0.0
    elif walk_on > 0.5 and jump_on < 0.5:
        vel_mag = 0.45
        move_speed_state = 1.0
    else:
        vel_mag = 0.90
        move_speed_state = 2.0

    action_vec = np.array(
        [
            round(dx_px, 2),
            round(dy_px, 2),
            float(move_class),
            jump_on,
            crouch_on,
            walk_on,
            lmb_on,
            rmb_on,
            float(ability_mask),
            reload_on,
        ],
        dtype=np.float32,
    )
    return action_vec, vel_mag, move_speed_state


# ==============================================================================
# DATASET FOR TEMPORAL IDM TRAINING (WITH SHARD-LEVEL SPLIT SUPPORT)
# ==============================================================================
def discover_gt_meta_files(shard_dir: str, require_ground_truth: bool = True) -> List[str]:
    meta_files = sorted(glob.glob(os.path.join(shard_dir, "*_meta.json")))
    valid_meta: List[str] = []

    for meta_path in meta_files:
        if "dryrun" in os.path.basename(meta_path).lower():
            continue
        try:
            with open(meta_path, "r", encoding="utf-8") as fp:
                meta = json.load(fp)
        except Exception:
            continue

        has_gt = bool(meta.get("has_ground_truth_actions", False))
        if require_ground_truth and not has_gt and len(meta_files) > 1:
            continue

        prefix = meta_path[: -len("_meta.json")]
        if (
            os.path.isfile(f"{prefix}_states_4hz.npy")
            and os.path.isfile(f"{prefix}_actions_4hz.npy")
            and os.path.isfile(f"{prefix}_idm_crops.npy")
        ):
            valid_meta.append(meta_path)

    return valid_meta


class TemporalIDMDataset(Dataset):
    def __init__(
        self,
        shard_dir: str,
        require_ground_truth: bool = True,
        meta_files_subset: Optional[List[str]] = None,
        split_label: str = "ALL",
    ) -> None:
        super().__init__()
        self.samples: List[Tuple[int, int, int]] = []
        self.states_list: List[np.ndarray] = []
        self.actions_list: List[np.ndarray] = []
        self.crops_list: List[np.ndarray] = []
        self.shard_names: List[str] = []

        if meta_files_subset is not None:
            meta_files = list(meta_files_subset)
        else:
            meta_files = discover_gt_meta_files(shard_dir, require_ground_truth=require_ground_truth)
            if not meta_files:
                self._create_fallback_shard(shard_dir)
                meta_files = sorted(glob.glob(os.path.join(shard_dir, "*_meta.json")))

        for meta_path in meta_files:
            prefix = meta_path[: -len("_meta.json")]
            states_path = f"{prefix}_states_4hz.npy"
            actions_path = f"{prefix}_actions_4hz.npy"
            crops_path = f"{prefix}_idm_crops.npy"

            if not (os.path.isfile(states_path) and os.path.isfile(actions_path) and os.path.isfile(crops_path)):
                continue

            states = np.load(states_path)
            actions = np.load(actions_path)
            crops = np.load(crops_path)

            if states.shape[0] < 3 or crops.shape[0] < TEMPORAL_FRAMES:
                continue

            shard_idx = len(self.states_list)
            self.states_list.append(states)
            self.actions_list.append(actions)
            self.crops_list.append(crops)
            self.shard_names.append(os.path.basename(prefix))

            n_macro = states.shape[0]
            n_crops = crops.shape[0]
            for macro_t in range(n_macro):
                crop_t = int(round((macro_t / max(1, n_macro - 1)) * (n_crops - 1)))
                crop_t = int(np.clip(crop_t, TEMPORAL_RADIUS, n_crops - 1 - TEMPORAL_RADIUS))
                self.samples.append((shard_idx, macro_t, crop_t))

        print(
            f"[IDM-DATA:{split_label}] Loaded {len(self.states_list)} GT shard(s) with "
            f"{len(self.samples):,} temporal windows."
        )

    @staticmethod
    def _create_fallback_shard(shard_dir: str) -> None:
        os.makedirs(shard_dir, exist_ok=True)
        prefix = os.path.join(shard_dir, "ascent_jett_atk_dryrun")
        n_4hz, n_20hz = 40, 200
        rng = np.random.default_rng(42)

        states_4hz = rng.uniform(0.0, 1.0, size=(n_4hz, STATE_DIM)).astype(np.float32)
        actions_4hz = np.zeros((n_4hz, ACTION_DIM), dtype=np.float32)
        actions_4hz[:, 0] = rng.normal(0.0, 45.0, size=n_4hz)
        actions_4hz[:, 1] = rng.normal(0.0, 25.0, size=n_4hz)
        actions_4hz[:, 2] = rng.integers(0, 9, size=n_4hz)
        actions_4hz[:, 6] = rng.integers(0, 2, size=n_4hz)

        crops = rng.integers(20, 220, size=(n_20hz, CROP_SIZE, CROP_SIZE), dtype=np.uint8)
        np.save(f"{prefix}_states_4hz.npy", states_4hz)
        np.save(f"{prefix}_time_4hz.npy", np.arange(n_4hz, dtype=np.float32) * 250.0)
        np.save(f"{prefix}_states_20hz.npy", rng.uniform(0.0, 1.0, size=(n_20hz, STATE_DIM)).astype(np.float32))
        np.save(f"{prefix}_time_20hz.npy", np.arange(n_20hz, dtype=np.float32) * 50.0)
        np.save(f"{prefix}_actions_4hz.npy", actions_4hz)
        np.save(f"{prefix}_idm_crops.npy", crops)
        with open(f"{prefix}_meta.json", "w", encoding="utf-8") as fp:
            json.dump({"vod_name": "ascent_jett_atk_dryrun", "has_ground_truth_actions": True}, fp)
        print("[IDM-DATA] Generated fallback dry-run shard in:", shard_dir)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        shard_idx, macro_t, crop_t = self.samples[idx]
        states = self.states_list[shard_idx]
        actions = self.actions_list[shard_idx]
        crops = self.crops_list[shard_idx]

        crop_window = crops[crop_t - TEMPORAL_RADIUS : crop_t + TEMPORAL_RADIUS + 1]
        crop_tensor = torch.from_numpy(crop_window.astype(np.float32) / 255.0)

        t_prev = max(0, macro_t - 1)
        t_next = min(states.shape[0] - 1, macro_t + 1)
        s_ctx = np.concatenate([states[t_prev], states[macro_t], states[t_next]], axis=0).copy()
        s_ctx[30:32] = 0.0
        s_ctx[STATE_DIM + 30 : STATE_DIM + 32] = 0.0
        s_ctx[2 * STATE_DIM + 30 : 2 * STATE_DIM + 32] = 0.0
        state_tensor = torch.from_numpy(s_ctx.astype(np.float32))

        mouse_t, move_cls, btn_t = unpack_action_targets(actions[macro_t])
        return (
            crop_tensor,
            state_tensor,
            torch.from_numpy(mouse_t),
            torch.tensor(move_cls, dtype=torch.long),
            torch.from_numpy(btn_t),
        )


# ==============================================================================
# TEMPORAL CNN + MLP INVERSE DYNAMICS ARCHITECTURE (CHECKPOINT-LOCKED)
# ==============================================================================
class TemporalConvIDM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.visual_encoder = nn.Sequential(
            nn.Conv2d(TEMPORAL_FRAMES, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.Conv2d(128, 192, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )

        self.state_encoder = nn.Sequential(
            nn.Linear(STATE_DIM * 3, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 128),
            nn.SiLU(inplace=True),
        )

        self.fusion_trunk = nn.Sequential(
            nn.Linear(192 + 128, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.10),
        )

        self.mouse_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 2),
            nn.Tanh(),
        )
        self.move_head = nn.Linear(256, NUM_MOVE_CLASSES)
        self.buttons_head = nn.Linear(256, NUM_BINARY_BUTTONS)

    def forward(
        self, crop_stack: torch.Tensor, state_context: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        v_feat = self.visual_encoder(crop_stack)
        s_feat = self.state_encoder(state_context)
        fused = self.fusion_trunk(torch.cat([v_feat, s_feat], dim=-1))

        mouse_pred = self.mouse_head(fused)
        move_logits = self.move_head(fused)
        button_logits = self.buttons_head(fused)
        return mouse_pred, move_logits, button_logits


def load_idm_checkpoint(save_path: str, device: torch.device) -> TemporalConvIDM:
    model = TemporalConvIDM().to(device)
    if os.path.isfile(save_path):
        ckpt = torch.load(save_path, map_location=device, weights_only=True)
        sd = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(sd, strict=True)
        print(f"[IDM-LOADED] Loaded trained IDM weights from: {save_path}")
    return model


@torch.no_grad()
def _evaluate_idm(
    model: TemporalConvIDM,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    huber_loss_fn: nn.Module,
    ce_loss_fn: nn.Module,
    bce_loss_fn: nn.Module,
) -> Tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    total_mouse_err = 0.0
    correct_move = 0
    total_samples = 0

    for crops_b, state_b, mouse_t, move_t, btn_t in loader:
        crops_b = crops_b.to(device, non_blocking=True)
        state_b = state_b.to(device, non_blocking=True)
        mouse_t = mouse_t.to(device, non_blocking=True)
        move_t = move_t.to(device, non_blocking=True)
        btn_t = btn_t.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
            mouse_pred, move_logits, btn_logits = model(crops_b, state_b)
            l_mouse = huber_loss_fn(mouse_pred, mouse_t) * 4.0
            l_move = ce_loss_fn(move_logits, move_t)
            l_btn = bce_loss_fn(btn_logits, btn_t)
            loss = l_mouse + l_move + l_btn

        bs = int(crops_b.size(0))
        total_samples += bs
        total_loss += float(loss.item()) * bs
        total_mouse_err += float(torch.abs(mouse_pred - mouse_t).mean().item()) * MAX_MOUSE_DELTA_PX * bs
        correct_move += int((move_logits.argmax(dim=-1) == move_t).sum().item())

    return (
        total_loss / max(1, total_samples),
        total_mouse_err / max(1, total_samples),
        (correct_move / max(1, total_samples)) * 100.0,
    )


# ==============================================================================
# TRAINING & CALIBRATED BATCHED GPU PSEUDO-LABELING PIPELINE
# ==============================================================================
def train_idm(
    shard_dir: str,
    save_path: str,
    epochs: int = 15,
    batch_size: int = 64,
    lr: float = 1e-3,
    from_scratch: bool = False,
    val_ratio: float = 0.20,
) -> TemporalConvIDM:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    gt_meta_files = discover_gt_meta_files(shard_dir=shard_dir, require_ground_truth=True)
    val_loader: Optional[DataLoader] = None

    if len(gt_meta_files) >= 2 and val_ratio > 0.0:
        shuffled = list(gt_meta_files)
        random.Random(42).shuffle(shuffled)
        n_val = max(1, min(len(shuffled) - 1, int(round(len(shuffled) * val_ratio))))
        val_files = sorted(shuffled[:n_val])
        train_files = sorted(shuffled[n_val:])

        train_dataset = TemporalIDMDataset(
            shard_dir=shard_dir, meta_files_subset=train_files, split_label="TRAIN"
        )
        val_dataset = TemporalIDMDataset(
            shard_dir=shard_dir, meta_files_subset=val_files, split_label="VAL"
        )
        print(f"[IDM-SPLIT] Held-out validation shard(s): {', '.join(val_dataset.shard_names)}")
        val_loader = DataLoader(
            val_dataset,
            batch_size=min(batch_size, max(1, len(val_dataset))),
            shuffle=False,
            num_workers=0,
            pin_memory=use_amp,
        )
    else:
        if len(gt_meta_files) == 1:
            print("[IDM-SPLIT] Only 1 GT shard found; training without held-out validation split.")
        train_dataset = TemporalIDMDataset(
            shard_dir=shard_dir,
            require_ground_truth=True,
            meta_files_subset=gt_meta_files if gt_meta_files else None,
            split_label="TRAIN",
        )

    effective_bs = min(batch_size, max(1, len(train_dataset)))
    loader = DataLoader(
        train_dataset,
        batch_size=effective_bs,
        shuffle=True,
        num_workers=0,
        pin_memory=use_amp,
    )

    model = TemporalConvIDM().to(device) if from_scratch else load_idm_checkpoint(save_path, device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"[IDM-MODEL] TemporalConvIDM ({param_count:,} params) on {device.type.upper()}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    huber_loss_fn = nn.SmoothL1Loss(beta=0.05)
    ce_loss_fn = nn.CrossEntropyLoss()
    pos_weight = torch.tensor([2.0, 2.0, 1.5, 1.6, 2.0, 2.5, 2.5, 2.5, 3.0, 2.5], device=device)
    bce_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_val_loss = float("inf")
    best_state_dict: Optional[Dict[str, torch.Tensor]] = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_mouse_err = 0.0
        correct_move = 0
        total_samples = 0

        for crops_b, state_b, mouse_t, move_t, btn_t in loader:
            crops_b = crops_b.to(device, non_blocking=True)
            state_b = state_b.to(device, non_blocking=True)
            mouse_t = mouse_t.to(device, non_blocking=True)
            move_t = move_t.to(device, non_blocking=True)
            btn_t = btn_t.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                mouse_pred, move_logits, btn_logits = model(crops_b, state_b)
                l_mouse = huber_loss_fn(mouse_pred, mouse_t) * 4.0
                l_move = ce_loss_fn(move_logits, move_t)
                l_btn = bce_loss_fn(btn_logits, btn_t)
                loss = l_mouse + l_move + l_btn

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            bs = int(crops_b.size(0))
            total_samples += bs
            total_loss += float(loss.item()) * bs
            total_mouse_err += float(torch.abs(mouse_pred - mouse_t).mean().item()) * MAX_MOUSE_DELTA_PX * bs
            correct_move += int((move_logits.argmax(dim=-1) == move_t).sum().item())

        scheduler.step()
        avg_loss = total_loss / max(1, total_samples)
        avg_px_mae = total_mouse_err / max(1, total_samples)
        move_acc = (correct_move / max(1, total_samples)) * 100.0
        vram_mb = (
            torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
            if use_amp
            else 0.0
        )

        if val_loader is not None:
            val_loss, val_mae, val_acc = _evaluate_idm(
                model, val_loader, device, use_amp, huber_loss_fn, ce_loss_fn, bce_loss_fn
            )
            best_tag = ""
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_tag = " *BEST*"
            print(
                f"  [Epoch {epoch:02d}/{epochs:02d}] "
                f"Train Loss: {avg_loss:.4f} (MAE {avg_px_mae:4.1f}px | WASD {move_acc:5.1f}%) || "
                f"Val Loss: {val_loss:.4f} (MAE {val_mae:4.1f}px | WASD {val_acc:5.1f}%) | "
                f"VRAM: {vram_mb:.0f} MB{best_tag}"
            )
        else:
            print(
                f"  [Epoch {epoch:02d}/{epochs:02d}] "
                f"Loss: {avg_loss:.4f} | Mouse MAE: {avg_px_mae:5.1f} px | "
                f"WASD Acc: {move_acc:5.1f}% | Peak VRAM: {vram_mb:.1f} MB"
            )

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict, strict=True)
        print(f"[IDM-BEST] Restored lowest validation-loss weights (Val Loss={best_val_loss:.4f}).")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": {
            "temporal_frames": TEMPORAL_FRAMES,
            "crop_size": CROP_SIZE,
            "state_dim": STATE_DIM,
            "action_dim": ACTION_DIM,
        },
    }
    torch.save(checkpoint, save_path)
    print(f"[SAVED] IDM weights saved to: {save_path}")
    return model


@torch.no_grad()
def label_unlabeled_shards(
    model: TemporalConvIDM,
    shard_dir: str,
    relabel_all: bool = False,
    phase3_only: bool = False,
    infer_batch_size: int = 256,
) -> int:
    """
    Runs low-RAM, batched GPU inference over unlabeled YouTube VOD shards:
      - NEVER overwrites hardware-logged Ground-Truth shards (`has_ground_truth_actions == True`).
      - Skips already pseudo-labeled shards (`idm_pseudo_labeled == True`) unless `relabel_all=True`.
      - When re-labeling an already pseudo-labeled shard, avoids compounding old-IDM mouse blends.
      - Preserves verified `VisualActionTracker` ammo-drop shots within `[1.5%, 55%]`.
      - Detects covered-minimap / 4:3 shards (`vis_move_ratio < 0.06`) so IDM recovers WASD motion.
    """
    device = next(model.parameters()).device
    use_amp = device.type == "cuda"
    model.eval()

    meta_files = sorted(glob.glob(os.path.join(shard_dir, "*_meta.json")))
    labeled_count = 0
    skipped_already_labeled = 0
    skipped_legacy = 0
    skipped_gt = 0

    for meta_path in meta_files:
        if "dryrun" in os.path.basename(meta_path).lower():
            continue
        try:
            with open(meta_path, "r", encoding="utf-8") as fp:
                meta: Dict[str, Any] = json.load(fp)
        except Exception:
            continue

        # Strict Ground-Truth protection: NEVER overwrite hardware-logged actions on disk
        has_gt = bool(meta.get("has_ground_truth_actions", False))
        if has_gt:
            skipped_gt += 1
            continue

        is_phase3 = "armor_active_ticks_4hz" in meta and "spike_planted_ticks_4hz" in meta
        if phase3_only and not is_phase3:
            skipped_legacy += 1
            continue

        already_labeled = bool(meta.get("idm_pseudo_labeled", False))
        if already_labeled and not relabel_all:
            skipped_already_labeled += 1
            continue

        prefix = meta_path[: -len("_meta.json")]
        states_path = f"{prefix}_states_4hz.npy"
        actions_path = f"{prefix}_actions_4hz.npy"
        crops_path = f"{prefix}_idm_crops.npy"

        if not (os.path.isfile(states_path) and os.path.isfile(crops_path)):
            continue

        states = np.load(states_path).astype(np.float32)
        existing_actions = (
            np.load(actions_path).astype(np.float32)
            if os.path.isfile(actions_path)
            else np.zeros((states.shape[0], ACTION_DIM), dtype=np.float32)
        )
        crops = np.load(crops_path)
        n_macro = states.shape[0]
        n_crops = crops.shape[0]

        if n_macro < 1 or n_crops < TEMPORAL_FRAMES:
            continue

        existing_shot_ratio = float(np.mean(existing_actions[:, 6] > 0.5))
        was_flooded = existing_shot_ratio > 0.55

        vis_move_ratio = float(np.mean(states[:, 31] >= 1.0))
        trust_minimap_movement = vis_move_ratio >= 0.06

        # On fresh shards, existing_actions holds raw VisualActionTracker optical flow (blend 65/35).
        # On --relabel-all of previously labeled shards, do not compound old-IDM mouse predictions.
        blend_existing_mouse = not already_labeled

        inferred_actions = np.zeros((n_macro, ACTION_DIM), dtype=np.float32)
        all_lmb_scores = np.zeros(n_macro, dtype=np.float32)

        for b0 in range(0, n_macro, infer_batch_size):
            b1 = min(n_macro, b0 + infer_batch_size)
            cur_bs = b1 - b0
            crop_batch_np = np.empty((cur_bs, TEMPORAL_FRAMES, CROP_SIZE, CROP_SIZE), dtype=np.float32)
            state_batch_np = np.empty((cur_bs, STATE_DIM * 3), dtype=np.float32)
            recoil_batch_np = np.empty(cur_bs, dtype=np.float32)

            for local_i, macro_t in enumerate(range(b0, b1)):
                crop_t = int(round((macro_t / max(1, n_macro - 1)) * (n_crops - 1)))
                crop_t = int(np.clip(crop_t, TEMPORAL_RADIUS, n_crops - 1 - TEMPORAL_RADIUS))
                win_u8 = crops[crop_t - TEMPORAL_RADIUS : crop_t + TEMPORAL_RADIUS + 1].astype(np.float32)
                crop_batch_np[local_i] = win_u8 / 255.0
                recoil_batch_np[local_i] = float(np.mean(np.abs(np.diff(win_u8, axis=0))))

                t_prev = max(0, macro_t - 1)
                t_next = min(n_macro - 1, macro_t + 1)
                s_ctx = np.concatenate([states[t_prev], states[macro_t], states[t_next]], axis=0).copy()
                s_ctx[30:32] = 0.0
                s_ctx[STATE_DIM + 30 : STATE_DIM + 32] = 0.0
                s_ctx[2 * STATE_DIM + 30 : 2 * STATE_DIM + 32] = 0.0
                state_batch_np[local_i] = s_ctx

            c_batch = torch.from_numpy(crop_batch_np).to(device, non_blocking=True)
            s_batch = torch.from_numpy(state_batch_np).to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                mouse_p, move_l, btn_l = model(c_batch, s_batch)

            mouse_np = mouse_p.float().cpu().numpy()
            move_cls_np = move_l.argmax(dim=-1).cpu().numpy()
            btn_probs_np = torch.sigmoid(btn_l).float().cpu().numpy()

            for local_i, macro_t in enumerate(range(b0, b1)):
                vis_act = existing_actions[macro_t].copy()
                if was_flooded:
                    vis_act[6] = 0.0
                all_lmb_scores[macro_t] = float(btn_probs_np[local_i, 3]) * (
                    1.0 + 0.05 * min(12.0, float(recoil_batch_np[local_i]))
                )
                act_vec, vel_mag, move_state = pack_predictions_to_action_and_micro(
                    mouse_pred=mouse_np[local_i],
                    move_class=int(move_cls_np[local_i]),
                    button_probs=btn_probs_np[local_i],
                    existing_visual_action=vis_act,
                    state_row=states[macro_t],
                    crop_recoil_delta=float(recoil_batch_np[local_i]),
                    trust_minimap_movement=trust_minimap_movement,
                    blend_existing_mouse=blend_existing_mouse,
                )
                inferred_actions[macro_t] = act_vec
                states[macro_t, 30] = vel_mag
                states[macro_t, 31] = move_state

        cur_shot_ratio = float(np.mean(inferred_actions[:, 6] > 0.5))
        if was_flooded or cur_shot_ratio < 0.015 or cur_shot_ratio > 0.55:
            gun_mask = states[:, 23] >= 1.0
            thresh = float(np.percentile(all_lmb_scores, 82))
            inferred_actions[:, 6] = np.where(
                np.logical_and(gun_mask, all_lmb_scores >= thresh), 1.0, 0.0
            ).astype(np.float32)

        np.save(actions_path, inferred_actions)
        np.save(states_path, states)
        meta["idm_pseudo_labeled"] = True
        meta["shots_detected_4hz"] = int(np.sum(inferred_actions[:, 6] > 0.5))
        meta["moving_ticks_4hz"] = int(np.sum(states[:, 31] >= 1.0))
        with open(meta_path, "w", encoding="utf-8") as fp:
            json.dump(meta, fp, indent=2)

        labeled_count += 1
        shot_pct = 100.0 * float(meta["shots_detected_4hz"]) / float(max(1, n_macro))
        print(
            f"[IDM-LABEL] Calibrated {n_macro} macro steps in shard: {os.path.basename(prefix)} "
            f"(Shots={meta['shots_detected_4hz']} [{shot_pct:.1f}%], Moving={meta['moving_ticks_4hz']}, "
            f"MinimapTrust={'YES' if trust_minimap_movement else 'IDM_FALLBACK'})"
        )

    print(
        f"[IDM-SUMMARY] Newly Labeled: {labeled_count} | "
        f"Already Labeled Skipped: {skipped_already_labeled} | "
        f"Legacy Skipped: {skipped_legacy} | "
        f"Ground-Truth Protected: {skipped_gt}"
    )
    return labeled_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Module 3: Inverse Dynamics Model (IDM) Trainer & VOD Pseudo-Labeler"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["train", "label", "both"],
        default="both",
        help="Execution mode: 'train' (on GT shards), 'label' (pseudo-label YouTube shards), or 'both'",
    )
    parser.add_argument(
        "--shard-dir",
        type=str,
        default=r"C:\valorant-coach\data\shards_npy",
        help="Directory containing extracted .npy shards from Module 2",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default=r"C:\valorant-coach\checkpoints\idm_v1.pt",
        help="Output path for trained IDM checkpoint",
    )
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs (default: 15)")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size (default: 64)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Peak learning rate (default: 1e-3)")
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.20,
        help="Fraction of GT shards held out for validation when 2+ GT shards exist (default: 0.20)",
    )
    parser.add_argument(
        "--from-scratch",
        action="store_true",
        help="Initialize fresh TemporalConvIDM weights instead of warm-starting from save-path",
    )
    parser.add_argument(
        "--relabel-all",
        action="store_true",
        help="Re-run IDM pseudo-labeling over all non-GT shards (GT shards remain strictly protected)",
    )
    parser.add_argument(
        "--phase3-only",
        action="store_true",
        help="Restrict `--mode label` to clean Phase-3 shards (skips legacy shards)",
    )
    return parser.parse_args()


def main() -> None:
    set_seed(42)
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 72)
    print(" VALORANT AI COACH - MODULE 3: INVERSE DYNAMICS MODEL (IDM) TRAINER")
    print("=" * 72)
    print(f" * Execution Mode   : {args.mode.upper()}")
    print(f" * Shard Directory  : {args.shard_dir}")
    print(f" * Checkpoint Path  : {args.save_path}")
    print(f" * Training Epochs  : {args.epochs} (Batch Size: {args.batch_size} | Val Ratio: {args.val_ratio:.2f})")
    print("=" * 72)

    if args.mode in ("train", "both"):
        model = train_idm(
            shard_dir=args.shard_dir,
            save_path=args.save_path,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            from_scratch=args.from_scratch,
            val_ratio=args.val_ratio,
        )
    else:
        model = load_idm_checkpoint(args.save_path, device)

    if args.mode in ("label", "both"):
        label_unlabeled_shards(
            model=model,
            shard_dir=args.shard_dir,
            relabel_all=args.relabel_all,
            phase3_only=args.phase3_only,
        )

    print("\n[COMPLETE] Module 3 IDM training & pseudo-labeling finished.")


if __name__ == "__main__":
    main()