#!/usr/bin/env python3
r"""
Engine A - Phase 2: 100% Proprietary PyTorch Multi-Head Valorant HUD Network
Target Environment: PC #2 (Intel i7-12700H | 16 GB RAM | RTX 3060 6GB VRAM | venv_pc2)
License / IP Provenance: 100% Custom PyTorch Code (Zero AGPL / Copyleft Dependencies)

Replaces brittle OpenCV HUD heuristics with a compact (~0.83M param, <0.04 GB VRAM)
multi-crop CNN operating on fixed 1920x1080 Valorant HUD coordinates:
  - round_phase   : 5 classes (ALIVE_POV, BUY_PHASE, POST_ROUND, DEAD_SPECTATING, LOBBY_OR_MENU)
  - allies_alive  : 6 classes (0..5) via shared TeamAliveCounter branch
  - enemies_alive : 6 classes (0..5) via shared TeamAliveCounter branch
  - spike_planted : binary (0=unplanted, 1=planted red spike icon)
  - armor_tier    : 3 classes (0=None/0, 1=Light/1-25, 2=Heavy/26-50)
  - weapon_tier   : 3 classes (0=Knife/Utility, 1=Eco/Sidearm, 2=Rifle/Primary)
  - abilities     : 4 independent binary slots [C_ready, Q_ready, E_ready, X_ready]
                    (cropped with y=942..1072 to capture numeric cooldown timers ABOVE icons)
"""

import argparse
import json
import os
import random
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SRC_DIR)

DEFAULT_DATASET_DIR = os.path.join(ROOT_DIR, "data", "hud_dataset")
DEFAULT_LABELS_JSONL = os.path.join(DEFAULT_DATASET_DIR, "labels.jsonl")
DEFAULT_HUD_CHECKPOINT = os.path.join(ROOT_DIR, "checkpoints", "hud_net_v1.pt")

PHASE_CLASSES: List[str] = [
    "ALIVE_POV",
    "BUY_PHASE",
    "POST_ROUND",
    "DEAD_SPECTATING",
    "LOBBY_OR_MENU",
]
PHASE_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(PHASE_CLASSES)}

ARMOR_CLASSES: List[str] = ["NONE_0", "LIGHT_1_25", "HEAVY_26_50"]
ARMOR_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(ARMOR_CLASSES)}
ARMOR_ID_TO_NORM: Dict[int, float] = {0: 0.0, 1: 0.5, 2: 1.0}

WEAPON_CLASSES: List[str] = ["KNIFE_OR_UTILITY", "ECO_SIDEARM", "RIFLE_PRIMARY"]
WEAPON_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(WEAPON_CLASSES)}
WEAPON_ID_TO_STATE: Dict[int, float] = {0: 0.0, 1: 1.0, 2: 3.0}

ABILITY_SLOTS: List[str] = ["C", "Q", "E", "X"]

# Canonical 1920x1080 Fixed HUD ROIs: (x1, y1, x2, y2) and target resize (width, height)
HUD_ROIS: Dict[str, Tuple[Tuple[int, int, int, int], Tuple[int, int]]] = {
    "banner": ((680, 130, 1240, 290), (128, 48)),        # BUY PHASE / PRESS B / ROUND WON-LOST
    "spec_plate": ((14, 780, 310, 895), (96, 48)),       # Bottom-left <PLAYER> SWITCH PLAYER
    "combat_rep": ((1505, 360, 1905, 650), (96, 72)),    # KILLED BY + COMBAT REPORT panel
    "hp_armor": ((512, 986, 676, 1062), (128, 48)),      # Bottom-left Armor + HP digits
    "ally_bar": ((440, 12, 762, 72), (256, 48)),         # Top-left 5 ally portrait slots
    "enemy_bar": ((1158, 12, 1480, 72), (256, 48)),      # Top-right 5 enemy portrait slots
    "timer": ((908, 14, 1012, 76), (64, 48)),            # Top-center timer / red spike icon
    "abilities": ((720, 942, 1200, 1072), (256, 64)),    # C/Q/E/X icons + cooldown timers ABOVE + pips
    "ammo": ((1256, 982, 1484, 1066), (128, 48)),        # Bottom-right magazine + reserve ammo
}

ROI_KEYS: Tuple[str, ...] = tuple(HUD_ROIS.keys())


def ensure_1080p_bgr(frame_bgr: np.ndarray) -> np.ndarray:
    if frame_bgr.shape[1] != 1920 or frame_bgr.shape[0] != 1080:
        return cv2.resize(frame_bgr, (1920, 1080), interpolation=cv2.INTER_LINEAR)
    return frame_bgr


def extract_hud_crops_chw(frame_bgr: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Extracts all 9 canonical HUD ROIs from a BGR frame and returns float32 RGB tensors
    normalized to [0, 1] in CHW layout.
    """
    f1080 = ensure_1080p_bgr(frame_bgr)
    crops: Dict[str, np.ndarray] = {}
    for key, ((x1, y1, x2, y2), (tw, th)) in HUD_ROIS.items():
        patch = f1080[y1:y2, x1:x2]
        resized = cv2.resize(patch, (tw, th), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
        crops[key] = np.transpose(rgb, (2, 0, 1))
    return crops


def render_hud_inspection_composite_rgb(frame_bgr: np.ndarray) -> np.ndarray:
    """
    Renders a crisp 1280x540 RGB composite showing the zoomed HUD regions (full 5v5
    Scoreboard, Top Banner, Spectator Plate, Combat Report, and Zoomed Bottom HUD)
    for rapid human labeling.
    """
    f = ensure_1080p_bgr(frame_bgr)
    canvas = np.full((540, 1280, 3), (18, 22, 28), dtype=np.uint8)

    # 1. Top Scoreboard (All 5 Allies + Timer/Spike + All 5 Enemies)
    sb = cv2.resize(f[8:82, 430:1490], (1060, 76), interpolation=cv2.INTER_CUBIC)
    canvas[22:98, 110:1170] = sb
    cv2.putText(
        canvas, "TOP SCOREBOARD (ALLIES LEFT | TIMER/SPIKE CENTER | ENEMIES RIGHT)",
        (110, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 229, 255), 1, cv2.LINE_AA,
    )

    # 2. Top-Center Phase Banner
    bn = cv2.resize(f[130:290, 680:1240], (420, 120), interpolation=cv2.INTER_AREA)
    canvas[122:242, 16:436] = bn
    cv2.putText(
        canvas, "TOP-CENTER BANNER (BUY / POST-ROUND)",
        (16, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 229, 255), 1, cv2.LINE_AA,
    )

    # 3. Bottom-Left Spectator Nameplate
    sp = cv2.resize(f[780:895, 14:310], (420, 118), interpolation=cv2.INTER_CUBIC)
    canvas[264:382, 16:436] = sp
    cv2.putText(
        canvas, "SPECTATOR NAMEPLATE ('SWITCH PLAYER')",
        (16, 257), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 229, 255), 1, cv2.LINE_AA,
    )

    # 4. Scaled Full Frame Context (center)
    ctx = cv2.resize(f, (440, 248), interpolation=cv2.INTER_AREA)
    canvas[126:374, 452:892] = ctx
    cv2.putText(
        canvas, "FULL FRAME CONTEXT",
        (452, 119), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 229, 255), 1, cv2.LINE_AA,
    )

    # 5. Right-Side Combat Report
    cr = cv2.resize(f[360:650, 1505:1905], (356, 258), interpolation=cv2.INTER_AREA)
    canvas[122:380, 908:1264] = cr
    cv2.putText(
        canvas, "COMBAT REPORT / KILLED BY",
        (908, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 110, 120), 1, cv2.LINE_AA,
    )

    # 6. Bottom Zoomed HUD Strip (Armor/HP | C-Q-E-X + Cooldowns | Ammo)
    bh = cv2.resize(f[942:1076, 505:1495], (1248, 134), interpolation=cv2.INTER_CUBIC)
    canvas[400:534, 16:1264] = bh
    cv2.putText(
        canvas, "BOTTOM HUD (ZOOMED): ARMOR | HP | C-Q-E-X COOLDOWNS & PIPS | AMMO",
        (16, 394), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 135), 1, cv2.LINE_AA,
    )

    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


class ConvBNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, stride: int = 1, pad: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=stride, padding=pad, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResBlock(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.conv1 = ConvBNAct(ch, ch, k=3, stride=1, pad=1)
        self.conv2 = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(ch),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.conv2(self.conv1(x)))


class TinyROIEncoder(nn.Module):
    """Lightweight convolutional feature extractor tailored to fixed-layout HUD crops."""

    def __init__(self, out_dim: int = 64, base_ch: int = 24) -> None:
        super().__init__()
        c1 = base_ch
        c2 = base_ch * 2
        self.net = nn.Sequential(
            ConvBNAct(3, c1, k=3, stride=2, pad=1),
            ResBlock(c1),
            ConvBNAct(c1, c2, k=3, stride=2, pad=1),
            ResBlock(c2),
            ConvBNAct(c2, out_dim, k=3, stride=2, pad=1),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SpatialStripEncoder(nn.Module):
    """
    Preserves horizontal spatial layout (e.g. 4 ability slots or 5 portrait slots)
    via AdaptiveAvgPool2d((1, num_bins)) before projecting to a compact embedding.
    """

    def __init__(self, num_bins: int = 4, out_dim: int = 128, base_ch: int = 24) -> None:
        super().__init__()
        c1 = base_ch
        c2 = base_ch * 2
        c3 = base_ch * 3
        self.conv = nn.Sequential(
            ConvBNAct(3, c1, k=3, stride=2, pad=1),
            ResBlock(c1),
            ConvBNAct(c1, c2, k=3, stride=2, pad=1),
            ResBlock(c2),
            ConvBNAct(c2, c3, k=3, stride=2, pad=1),
            ResBlock(c3),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, num_bins))
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c3 * num_bins, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.pool(self.conv(x)))


class ValorantMultiHeadHUDNet(nn.Module):
    """
    Proprietary Multi-Head HUD Network (~0.83M params).
    Takes a dictionary of the 9 canonical HUD crop tensors and predicts all core Engine A HUD states.
    """

    def __init__(self, dropout: float = 0.20) -> None:
        super().__init__()
        self.enc_banner = TinyROIEncoder(out_dim=64, base_ch=20)
        self.enc_spec = TinyROIEncoder(out_dim=48, base_ch=16)
        self.enc_combat = TinyROIEncoder(out_dim=48, base_ch=16)
        self.enc_hp_armor = TinyROIEncoder(out_dim=64, base_ch=20)
        self.enc_timer = TinyROIEncoder(out_dim=48, base_ch=16)
        self.enc_ammo = TinyROIEncoder(out_dim=64, base_ch=20)

        # Shared portrait counter encoder applied to BOTH ally_bar and enemy_bar (doubles data!)
        self.enc_team_bar = SpatialStripEncoder(num_bins=5, out_dim=128, base_ch=24)
        # Spatial encoder preserving left-to-right C, Q, E, X ability slot alignment
        self.enc_abilities = SpatialStripEncoder(num_bins=4, out_dim=128, base_ch=24)

        phase_in_dim = 64 + 48 + 48 + 64 + 48 + 64
        self.head_phase = nn.Sequential(
            nn.Linear(phase_in_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, len(PHASE_CLASSES)),
        )
        self.head_team_alive = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(128, 6),  # 0..5 alive portraits
        )
        self.head_spike = nn.Sequential(
            nn.Dropout(dropout * 0.5),
            nn.Linear(48, 1),
        )
        self.head_armor = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(64, len(ARMOR_CLASSES)),
        )
        self.head_weapon = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(64, len(WEAPON_CLASSES)),
        )
        self.head_abilities = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(128, len(ABILITY_SLOTS)),  # [C, Q, E, X]
        )

    def forward(self, crops: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        f_banner = self.enc_banner(crops["banner"])
        f_spec = self.enc_spec(crops["spec_plate"])
        f_combat = self.enc_combat(crops["combat_rep"])
        f_hp = self.enc_hp_armor(crops["hp_armor"])
        f_timer = self.enc_timer(crops["timer"])
        f_ammo = self.enc_ammo(crops["ammo"])

        f_ally = self.enc_team_bar(crops["ally_bar"])
        f_enemy = self.enc_team_bar(crops["enemy_bar"])
        f_ab = self.enc_abilities(crops["abilities"])

        f_phase = torch.cat([f_banner, f_spec, f_combat, f_hp, f_timer, f_ammo], dim=-1)

        return {
            "phase_logits": self.head_phase(f_phase),
            "allies_logits": self.head_team_alive(f_ally),
            "enemies_logits": self.head_team_alive(f_enemy),
            "spike_logit": self.head_spike(f_timer).squeeze(-1),
            "armor_logits": self.head_armor(f_hp),
            "weapon_logits": self.head_weapon(f_ammo),
            "ability_logits": self.head_abilities(f_ab),
        }


class HUDLabeledDataset(Dataset):
    """Loads 100% human-labeled 1080p frames from `data/hud_dataset/labels.jsonl`."""

    def __init__(self, records: List[Dict[str, Any]], augment: bool = False) -> None:
        self.records = records
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    @staticmethod
    def _augment_patch(img_chw: np.ndarray, allow_hflip: bool = False) -> np.ndarray:
        out = img_chw.copy()
        if allow_hflip and random.random() < 0.5:
            out = out[:, :, ::-1].copy()
        # Mild brightness / contrast jitter for map-lighting & compression robustness
        if random.random() < 0.75:
            alpha = random.uniform(0.88, 1.12)
            beta = random.uniform(-0.04, 0.04)
            out = np.clip(out * alpha + beta, 0.0, 1.0)
        # Subtle pixel jitter (1-2px translation) to handle slight OBS/YT scaling differences
        if random.random() < 0.5:
            dx = random.randint(-2, 2)
            dy = random.randint(-1, 1)
            out = np.roll(out, shift=(dy, dx), axis=(1, 2))
        if random.random() < 0.35:
            noise = np.random.normal(0.0, 0.012, size=out.shape).astype(np.float32)
            out = np.clip(out + noise, 0.0, 1.0)
        return out

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        rec = self.records[idx]
        img_path = str(rec["image_path"])
        frame = cv2.imread(img_path)
        if frame is None:
            frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

        crops_np = extract_hud_crops_chw(frame)
        crops_t: Dict[str, torch.Tensor] = {}
        for k, arr in crops_np.items():
            if self.augment:
                # Portrait bars are order-invariant for total alive count -> horizontal flip is valid
                arr = self._augment_patch(arr, allow_hflip=(k in ("ally_bar", "enemy_bar")))
            crops_t[k] = torch.from_numpy(arr.astype(np.float32))

        phase_id = int(PHASE_TO_ID.get(str(rec.get("round_phase", "ALIVE_POV")), 0))
        allies_alive = int(rec.get("allies_alive", -1))
        enemies_alive = int(rec.get("enemies_alive", -1))
        spike_planted = int(rec.get("spike_planted", -1))
        armor_raw = rec.get("armor_tier", -1)
        armor_id = int(ARMOR_TO_ID.get(str(armor_raw), -1)) if isinstance(armor_raw, str) else int(armor_raw)
        weapon_raw = rec.get("weapon_tier", -1)
        weapon_id = int(WEAPON_TO_ID.get(str(weapon_raw), -1)) if isinstance(weapon_raw, str) else int(weapon_raw)

        ab_list = rec.get("abilities", [-1, -1, -1, -1])
        if not isinstance(ab_list, list) or len(ab_list) != 4:
            ab_list = [-1, -1, -1, -1]
        ab_arr = np.array([int(x) for x in ab_list], dtype=np.float32)

        targets = {
            "phase": torch.tensor(phase_id, dtype=torch.long),
            "allies": torch.tensor(allies_alive, dtype=torch.long),
            "enemies": torch.tensor(enemies_alive, dtype=torch.long),
            "spike": torch.tensor(float(spike_planted), dtype=torch.float32),
            "armor": torch.tensor(armor_id, dtype=torch.long),
            "weapon": torch.tensor(weapon_id, dtype=torch.long),
            "abilities": torch.from_numpy(ab_arr),
        }
        return crops_t, targets


def _masked_ce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    valid = targets >= 0
    if not bool(valid.any()):
        return logits.sum() * 0.0
    return F.cross_entropy(
        logits[valid],
        targets[valid],
        weight=weight,
        label_smoothing=label_smoothing,
    )


def _masked_bce_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    valid = targets >= 0.0
    if not bool(valid.any()):
        return logits.sum() * 0.0
    return F.binary_cross_entropy_with_logits(logits[valid], targets[valid])


def load_deduped_labels(labels_jsonl: str) -> List[Dict[str, Any]]:
    """Loads `labels.jsonl` keeping the most recent label entry for each `image_path`."""
    if not os.path.isfile(labels_jsonl):
        return []
    by_path: Dict[str, Dict[str, Any]] = {}
    with open(labels_jsonl, "r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                img_p = str(rec.get("image_path", "")).strip()
                if img_p and os.path.isfile(img_p):
                    by_path[os.path.normcase(os.path.abspath(img_p))] = rec
            except Exception:
                continue
    return list(by_path.values())


def train_hud_network(
    labels_jsonl: str = DEFAULT_LABELS_JSONL,
    output_ckpt: str = DEFAULT_HUD_CHECKPOINT,
    epochs: int = 35,
    batch_size: int = 32,
    lr: float = 1.5e-3,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Optional[str]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    records = load_deduped_labels(labels_jsonl)
    if len(records) < 20:
        print(
            f"[HUD-TRAIN-ERR] Need at least 20 labeled frames in {labels_jsonl} "
            f"(found {len(records)}). Run `src/hud_labeler.py` first."
        )
        return None

    # Stratified split by round_phase so validation always covers every labeled phase
    by_phase: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        p = str(rec.get("round_phase", "ALIVE_POV"))
        by_phase.setdefault(p, []).append(rec)

    train_recs: List[Dict[str, Any]] = []
    val_recs: List[Dict[str, Any]] = []
    for phase_name, grp in by_phase.items():
        random.shuffle(grp)
        n_val = max(1, int(round(len(grp) * val_ratio))) if len(grp) >= 4 else 0
        val_recs.extend(grp[:n_val])
        train_recs.extend(grp[n_val:])

    if not val_recs:
        val_recs = train_recs[-max(2, len(train_recs) // 6) :]
        train_recs = train_recs[: -len(val_recs)]

    print(
        f"[HUD-TRAIN] Loaded {len(records)} labeled 1080p frames "
        f"(Train={len(train_recs)}, Val={len(val_recs)})"
    )
    phase_counts = Counter(str(r.get("round_phase", "ALIVE_POV")) for r in train_recs)
    print(f"[HUD-TRAIN] Train Phase Distribution: {dict(phase_counts)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    # Mild inverse-sqrt class weights to prevent rare phases (POST_ROUND / LOBBY) from being ignored
    total_tr = max(1, len(train_recs))
    w_list: List[float] = []
    for cname in PHASE_CLASSES:
        cnt = max(1, phase_counts.get(cname, 0))
        w_list.append(float(np.clip(np.sqrt(total_tr / (len(PHASE_CLASSES) * cnt)), 0.6, 3.0)))
    phase_weights = torch.tensor(w_list, dtype=torch.float32, device=device)

    train_ds = HUDLabeledDataset(train_recs, augment=True)
    val_ds = HUDLabeledDataset(val_recs, augment=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = ValorantMultiHeadHUDNet(dropout=0.20).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[HUD-TRAIN] Model: ValorantMultiHeadHUDNet ({n_params/1e6:.2f}M params) on {device}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_score = -1.0
    best_metrics: Dict[str, float] = {}
    os.makedirs(os.path.dirname(output_ckpt), exist_ok=True)

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_steps = 0

        for crops_b, tgt_b in train_loader:
            crops_dev = {k: v.to(device, non_blocking=True) for k, v in crops_b.items()}
            tgt_dev = {k: v.to(device, non_blocking=True) for k, v in tgt_b.items()}

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                out = model(crops_dev)
                loss_phase = _masked_ce_loss(
                    out["phase_logits"], tgt_dev["phase"], weight=phase_weights, label_smoothing=0.04
                )
                loss_allies = _masked_ce_loss(out["allies_logits"], tgt_dev["allies"])
                loss_enemies = _masked_ce_loss(out["enemies_logits"], tgt_dev["enemies"])
                loss_spike = _masked_bce_loss(out["spike_logit"], tgt_dev["spike"])
                loss_armor = _masked_ce_loss(out["armor_logits"], tgt_dev["armor"])
                loss_weapon = _masked_ce_loss(out["weapon_logits"], tgt_dev["weapon"])
                loss_ab = _masked_bce_loss(out["ability_logits"], tgt_dev["abilities"])

                loss = (
                    2.0 * loss_phase
                    + 1.0 * loss_allies
                    + 1.0 * loss_enemies
                    + 1.0 * loss_spike
                    + 1.0 * loss_armor
                    + 1.0 * loss_weapon
                    + 1.5 * loss_ab
                )

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            tr_loss_sum += float(loss.item())
            tr_steps += 1

        scheduler.step()

        # Validation pass
        model.eval()
        counts = {k: [0, 0] for k in ("phase", "allies", "enemies", "spike", "armor", "weapon", "ab")}
        with torch.no_grad():
            for crops_b, tgt_b in val_loader:
                crops_dev = {k: v.to(device) for k, v in crops_b.items()}
                tgt_dev = {k: v.to(device) for k, v in tgt_b.items()}
                out = model(crops_dev)

                def _acc_cls(logits: torch.Tensor, y: torch.Tensor, name: str) -> None:
                    m = y >= 0
                    if bool(m.any()):
                        preds = logits[m].argmax(dim=-1)
                        counts[name][0] += int((preds == y[m]).sum().item())
                        counts[name][1] += int(m.sum().item())

                _acc_cls(out["phase_logits"], tgt_dev["phase"], "phase")
                _acc_cls(out["allies_logits"], tgt_dev["allies"], "allies")
                _acc_cls(out["enemies_logits"], tgt_dev["enemies"], "enemies")
                _acc_cls(out["armor_logits"], tgt_dev["armor"], "armor")
                _acc_cls(out["weapon_logits"], tgt_dev["weapon"], "weapon")

                m_sp = tgt_dev["spike"] >= 0.0
                if bool(m_sp.any()):
                    sp_pred = (torch.sigmoid(out["spike_logit"][m_sp]) >= 0.5).float()
                    counts["spike"][0] += int((sp_pred == tgt_dev["spike"][m_sp]).sum().item())
                    counts["spike"][1] += int(m_sp.sum().item())

                m_ab = tgt_dev["abilities"] >= 0.0
                if bool(m_ab.any()):
                    ab_pred = (torch.sigmoid(out["ability_logits"][m_ab]) >= 0.5).float()
                    counts["ab"][0] += int((ab_pred == tgt_dev["abilities"][m_ab]).sum().item())
                    counts["ab"][1] += int(m_ab.sum().item())

        metrics = {
            k: (v[0] / float(v[1])) if v[1] > 0 else 1.0
            for k, v in counts.items()
        }
        composite = (
            0.30 * metrics["phase"]
            + 0.15 * metrics["allies"]
            + 0.15 * metrics["enemies"]
            + 0.10 * metrics["spike"]
            + 0.10 * metrics["armor"]
            + 0.10 * metrics["weapon"]
            + 0.10 * metrics["ab"]
        )

        if composite >= best_score:
            best_score = composite
            best_metrics = metrics
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "phase_classes": PHASE_CLASSES,
                    "armor_classes": ARMOR_CLASSES,
                    "weapon_classes": WEAPON_CLASSES,
                    "ability_slots": ABILITY_SLOTS,
                    "hud_rois": HUD_ROIS,
                    "val_metrics": metrics,
                    "best_composite_score": round(best_score, 4),
                    "num_train_samples": len(train_recs),
                    "num_val_samples": len(val_recs),
                },
                output_ckpt,
            )

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"Epoch {ep:02d}/{epochs:02d} | Loss={tr_loss_sum/max(1, tr_steps):.4f} | "
                f"Val Phase={metrics['phase']*100:.1f}% | Ally={metrics['allies']*100:.1f}% | "
                f"Enemy={metrics['enemies']*100:.1f}% | Spike={metrics['spike']*100:.1f}% | "
                f"Armor={metrics['armor']*100:.1f}% | Wep={metrics['weapon']*100:.1f}% | "
                f"Abil={metrics['ab']*100:.1f}% | Comp={composite*100:.1f}%"
            )

    print(
        f"\n[HUD-TRAIN-DONE] Saved best proprietary HUD network to: {output_ckpt} "
        f"(Composite={best_score*100:.1f}% | Phase={best_metrics.get('phase', 0)*100:.1f}%)"
    )
    return output_ckpt


class HUDNetInference:
    """Fast GPU/CPU inference wrapper plugged directly into `vod_extractor.py`."""

    def __init__(
        self,
        checkpoint_path: str = DEFAULT_HUD_CHECKPOINT,
        device: Optional[str] = None,
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.use_amp = self.device.type == "cuda"
        self.model = ValorantMultiHeadHUDNet(dropout=0.0).to(self.device)

        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"HUDNet checkpoint not found: {checkpoint_path}")

        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
        self.model.eval()
        self.val_metrics: Dict[str, float] = ckpt.get("val_metrics", {})

    @torch.no_grad()
    def predict_frame(self, frame_bgr: np.ndarray) -> Dict[str, Any]:
        crops_np = extract_hud_crops_chw(frame_bgr)
        crops_t = {
            k: torch.from_numpy(v).unsqueeze(0).to(self.device, non_blocking=True)
            for k, v in crops_np.items()
        }
        with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=torch.float16):
            out = self.model(crops_t)

        phase_probs = F.softmax(out["phase_logits"].float(), dim=-1)[0].cpu().numpy()
        phase_id = int(np.argmax(phase_probs))
        allies_id = int(out["allies_logits"][0].argmax().item())
        enemies_id = int(out["enemies_logits"][0].argmax().item())
        spike_prob = float(torch.sigmoid(out["spike_logit"].float())[0].item())
        armor_id = int(out["armor_logits"][0].argmax().item())
        weapon_id = int(out["weapon_logits"][0].argmax().item())
        ab_probs = torch.sigmoid(out["ability_logits"].float())[0].cpu().numpy()

        ab_mask = 0
        for slot_i in range(4):
            if float(ab_probs[slot_i]) >= 0.5:
                ab_mask |= (1 << slot_i)

        return {
            "phase": PHASE_CLASSES[phase_id],
            "phase_id": phase_id,
            "phase_conf": round(float(phase_probs[phase_id]), 4),
            "allies_alive": float(max(1, allies_id)),
            "enemies_alive": float(max(1, enemies_id)),
            "raw_allies_alive": allies_id,
            "raw_enemies_alive": enemies_id,
            "spike_planted": spike_prob >= 0.5,
            "spike_prob": round(spike_prob, 4),
            "armor_tier": ARMOR_CLASSES[armor_id],
            "armor_norm": ARMOR_ID_TO_NORM[armor_id],
            "weapon_tier": WEAPON_CLASSES[weapon_id],
            "weapon_state_id": WEAPON_ID_TO_STATE[weapon_id],
            "gun_equipped": weapon_id > 0,
            "ability_bitmask": ab_mask,
            "ability_probs": [round(float(p), 3) for p in ab_probs.tolist()],
        }


def run_architecture_dry_run() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ValorantMultiHeadHUDNet().to(device)
    n_params = sum(p.numel() for p in model.parameters())

    dummy_frame = np.random.randint(0, 255, size=(1080, 1920, 3), dtype=np.uint8)
    crops_np = extract_hud_crops_chw(dummy_frame)
    batch_t = {
        k: torch.from_numpy(np.stack([v] * 16, axis=0)).to(device)
        for k, v in crops_np.items()
    }

    # Verify forward + backward pass
    out = model(batch_t)
    dummy_loss = sum(v.float().mean() for v in out.values())
    dummy_loss.backward()

    # Benchmark inference throughput on 100 frames
    model.eval()
    single_t = {k: torch.from_numpy(v).unsqueeze(0).to(device) for k, v in crops_np.items()}
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(100):
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                _ = model(single_t)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    vram_mb = (torch.cuda.memory_allocated(device) / (1024.0**2)) if device.type == "cuda" else 0.0

    print(f"[HUD-NET DRY-RUN] Device: {device} | Params: {n_params:,} ({n_params/1e6:.2f}M)")
    print(f"[HUD-NET DRY-RUN] Resident VRAM: {vram_mb:.1f} MB | Single-Frame Throughput: {100.0/dt:.1f} FPS ({dt*10.0:.2f} ms/frame)")
    print("[HUD-NET DRY-RUN] Output Shapes:", {k: tuple(v.shape) for k, v in out.items()})
    print("[HUD-NET DRY-RUN] PASS — 100% proprietary PyTorch HUD network verified.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Engine A Phase 2: Proprietary Multi-Head HUD Network")
    parser.add_argument("--dry-run", action="store_true", help="Benchmark model params, VRAM, and FPS")
    parser.add_argument("--train", action="store_true", help="Train on labeled frames in labels.jsonl")
    parser.add_argument("--labels", type=str, default=DEFAULT_LABELS_JSONL)
    parser.add_argument("--out", type=str, default=DEFAULT_HUD_CHECKPOINT)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.dry_run:
        run_architecture_dry_run()
    elif args.train:
        train_hud_network(
            labels_jsonl=args.labels,
            output_ckpt=args.out,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )
    else:
        print("Use `--dry-run` to benchmark or `--train` to train on data\\hud_dataset\\labels.jsonl.")