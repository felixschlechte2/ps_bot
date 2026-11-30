"""Transformer network: one token per board space, per player seat and for the
game state. Outputs policy logits over all actions (canonical frame), win
logits per seat (softmax over present seats = win chances) and the expected
final score per seat (auxiliary target)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import alphazero  # noqa: F401  (adds the build directory to sys.path)
import ps_engine

NUM_CELLS = ps_engine.NUM_CELLS
NUM_ACTIONS = ps_engine.NUM_ACTIONS
MAX_PLAYERS = ps_engine.MAX_PLAYERS
SCORE_SCALE = 100.0  # score targets are divided by this


@dataclass
class ModelConfig:
    d_model: int = 128
    layers: int = 6
    heads: int = 8
    ff: int = 512
    plant_dim: int = 64  # size of the source/target projections for plant logits
    dropout: float = 0.0


class PsNet(nn.Module):
    def __init__(self, config: ModelConfig | None = None):
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config
        d = c.d_model
        self.cell_in = nn.Linear(ps_engine.CELL_FEATURES, d)
        self.player_in = nn.Linear(ps_engine.PLAYER_FEATURES, d)
        self.global_in = nn.Linear(ps_engine.GLOBAL_FEATURES, d)
        self.cell_pos = nn.Parameter(torch.randn(NUM_CELLS, d) * 0.02)
        self.seat_emb = nn.Parameter(torch.randn(MAX_PLAYERS, d) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d, c.heads, c.ff, c.dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, c.layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

        self.end_head = nn.Linear(d, 1)            # from the game token
        self.buy_head = nn.Linear(d, 4)            # from seat 0 (player to move)
        self.cell_head = nn.Linear(d, 3)           # setup, grow, harvest per space
        self.plant_src = nn.Linear(d, c.plant_dim)
        self.plant_dst = nn.Linear(d, c.plant_dim)
        self.value_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.score_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, cells, players, glob, mask):
        """cells [B,37,Fc], players [B,4,Fp], glob [B,Fg], mask [B,4] (1 = seat present).
        Returns policy logits [B,1485], win logits [B,4] (-inf for absent seats)
        and predicted final score / SCORE_SCALE [B,4]."""
        b = cells.shape[0]
        present = mask > 0.5
        tokens = torch.cat([
            self.cell_in(cells) + self.cell_pos,
            self.player_in(players) + self.seat_emb,
            self.global_in(glob).unsqueeze(1),
        ], dim=1)
        padding = torch.cat([
            torch.zeros(b, NUM_CELLS, dtype=torch.bool, device=cells.device),
            ~present,
            torch.zeros(b, 1, dtype=torch.bool, device=cells.device),
        ], dim=1)
        h = self.norm(self.encoder(tokens, src_key_padding_mask=padding))
        h_cells = h[:, :NUM_CELLS]
        h_players = h[:, NUM_CELLS:NUM_CELLS + MAX_PLAYERS]
        h_game = h[:, -1]

        cell_logits = self.cell_head(h_cells)  # [B,37,3]
        src = self.plant_src(h_cells)
        dst = self.plant_dst(h_cells)
        plant = torch.einsum("bsk,btk->bst", src, dst) / self.config.plant_dim ** 0.5
        # Same layout as the engine: end, buy x4, setup x37, grow x37, harvest x37, plant src*37+dst.
        policy = torch.cat([
            self.end_head(h_game),
            self.buy_head(h_players[:, 0]),
            cell_logits[..., 0], cell_logits[..., 1], cell_logits[..., 2],
            plant.reshape(b, NUM_CELLS * NUM_CELLS),
        ], dim=1)

        win_logits = self.value_head(h_players).squeeze(-1).masked_fill(~present, float("-inf"))
        score = self.score_head(h_players).squeeze(-1) * present
        return policy, win_logits, score


def amp_dtype(device) -> torch.dtype | None:
    """Mixed precision type for the device: bf16 where supported, fp16 on older
    GPUs (e.g. T4), None on CPU."""
    device = torch.device(device)
    if device.type != "cuda":
        return None
    # Only native bf16 (compute capability 8.0+, e.g. A100, L4). Older GPUs like
    # the T4 report bf16 as supported through slow emulation; they get fp16.
    native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    return torch.bfloat16 if native_bf16 else torch.float16


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


class Evaluator:
    """Runs the network on numpy batches (as produced by the engine)."""

    def __init__(self, model: PsNet, device: str | torch.device = "cpu"):
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.dtype = amp_dtype(self.device)

    @torch.inference_mode()
    def submit(self, cells, players, glob, mask):
        """Starts the evaluation; on a GPU it runs asynchronously, so the CPU
        can prepare the next batch meanwhile. The input arrays may be reused
        right after this call (copies to the GPU are synchronous)."""
        t = lambda a: torch.from_numpy(a).to(self.device)  # noqa: E731
        with torch.autocast(self.device.type, dtype=self.dtype or torch.bfloat16, enabled=self.dtype is not None):
            policy, win_logits, _ = self.model(t(cells), t(players), t(glob), t(mask))
        return policy, torch.softmax(win_logits.float(), dim=1).nan_to_num(0.0)

    @torch.inference_mode()
    def result(self, handle):
        policy, wins = handle
        return (np.ascontiguousarray(policy.float().cpu().numpy(), dtype=np.float32),
                np.ascontiguousarray(wins.cpu().numpy(), dtype=np.float32))

    def __call__(self, cells, players, glob, mask):
        return self.result(self.submit(cells, players, glob, mask))


def save_checkpoint(path: str, model: PsNet, optimizer=None, **extra) -> None:
    data = {"model_config": asdict(model.config), "model": model.state_dict(), **extra}
    if optimizer is not None:
        data["optimizer"] = optimizer.state_dict()
    tmp = path + ".tmp"
    torch.save(data, tmp)
    import os
    os.replace(tmp, path)


def load_checkpoint(path: str, device: str = "cpu") -> tuple[PsNet, dict]:
    data = torch.load(path, map_location=device, weights_only=False)
    model = PsNet(ModelConfig(**data["model_config"]))
    model.load_state_dict(data["model"])
    return model.to(device), data


def policy_loss(logits, target):
    return -(target * F.log_softmax(logits.float(), dim=1)).sum(1).mean()


def value_loss(win_logits, target, mask):
    log_p = F.log_softmax(win_logits.float(), dim=1).masked_fill(mask < 0.5, 0.0)
    return -(target * log_p).sum(1).mean()


def score_loss(score, target, mask):
    return (((score.float() - target) ** 2) * mask).sum(1).div(mask.sum(1)).mean()
