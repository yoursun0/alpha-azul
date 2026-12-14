"""Train Net on Remi Fabre's Faïence games and export the v1.1 prior.

Policy labels are the winner's drafts. Value labels are the final margin from
the side about to move, including the loser's positions so the value head can
be negative. Three passes re-read the games with a fresh color shuffle and a
lower learning rate. The pass with the best held-out winner-move accuracy is
the one written into the engine.
"""

from __future__ import annotations

import base64
import json
import random
import struct
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn

from azul_zero.net import Net
from azul_zero.rules import (
    ACTION_SPACE,
    COLOR_COUNT,
    FACTORY_COUNT,
    OBS_SIZE,
    Game,
    encode_observation,
    recolor_action,
)
from azul_zero.train import save_onnx

ROOT = Path(__file__).resolve().parents[2]
PARQUET = ROOT / "data" / "faience" / "train.parquet"
PACK_PATH = ROOT / "packages" / "engine" / "src" / "faience-net.ts"
CHECKPOINT = ROOT / "checkpoints" / "faience-v11.pt"
ONNX_PATH = ROOT / "checkpoints" / "faience-v11.onnx"
PUBLIC_ONNX = ROOT / "packages" / "web" / "public" / "model.onnx"

HOLDOUT_MOD = 20
ROUNDS = ((1e-3, 2), (3e-4, 2), (1e-4, 1))
BATCH = 512


def main() -> None:
    if not PARQUET.is_file():
        raise SystemExit(f"missing {PARQUET}; download the Faïence parquet first")
    torch.manual_seed(11)
    random.seed(11)
    np.random.seed(11)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    net = Net()
    best_state = {key: value.detach().clone() for key, value in net.state_dict().items()}
    best_hit = -1.0
    best_mae = 1e9
    for round_index, (lr, epochs) in enumerate(ROUNDS):
        print(f"pass {round_index + 1} lr {lr:g} epochs {epochs}")
        started = time.time()
        train_obs, train_act, train_value, train_weight, hold_obs, hold_act, hold_value, hold_weight, hold_legal = extract(
            augment_seed=1100 + round_index * 17
        )
        print(
            f"  samples train {len(train_act)} holdout {len(hold_act)} "
            f"winner-moves {int(train_weight.sum())} in {time.time() - started:.0f}s"
        )
        train(net, train_obs, train_act, train_value, train_weight, lr=lr, epochs=epochs)
        hit, mae = holdout_score(net, hold_obs, hold_act, hold_value, hold_weight, hold_legal)
        print(f"  holdout winner-move {hit:.3f} value mae {mae:.3f}")
        if hit > best_hit + 1e-4 or (abs(hit - best_hit) <= 1e-4 and mae < best_mae):
            best_hit = hit
            best_mae = mae
            best_state = {key: value.detach().clone() for key, value in net.state_dict().items()}
            print("  kept")
        else:
            net.load_state_dict(best_state)
            print("  restored previous pass")
    net.load_state_dict(best_state)
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), CHECKPOINT)
    save_onnx(net, ONNX_PATH)
    PUBLIC_ONNX.parent.mkdir(parents=True, exist_ok=True)
    PUBLIC_ONNX.write_bytes(ONNX_PATH.read_bytes())
    write_pack(net)
    print(f"wrote {PACK_PATH}")
    print(f"best holdout winner-move {best_hit:.3f} value mae {best_mae:.3f}")


def extract(augment_seed: int):
    table = pq.read_table(
        PARQUET,
        columns=["seed", "human_seat", "moves", "deals", "final"],
    )
    rows = table.to_pylist()
    rng = random.Random(augment_seed)
    seen: set[tuple[int, int, int, int, int]] = set()
    train_obs: list[np.ndarray] = []
    train_act: list[int] = []
    train_value: list[float] = []
    train_weight: list[float] = []
    hold_obs: list[np.ndarray] = []
    hold_act: list[int] = []
    hold_value: list[float] = []
    hold_weight: list[float] = []
    hold_legal: list[list[int]] = []
    kept = rejected = 0
    for row in rows:
        final = row["final"]
        if not final or not final["finished"]:
            continue
        scores = [int(score) for score in final["scores"]]
        moves = decode_moves(row["moves"])
        if len(moves) < 2:
            continue
        key = (int(row["seed"]), int(row["human_seat"]), len(moves), scores[0], scores[1])
        if key in seen:
            continue
        seen.add(key)
        positions = replay(row["deals"], moves, scores)
        if positions is None:
            rejected += 1
            continue
        kept += 1
        if kept % 1000 == 0:
            print(f"  extracted {kept}", flush=True)
        holdout = int(row["seed"]) % HOLDOUT_MOD == 0
        if scores[0] > scores[1]:
            winner = 0
        elif scores[1] > scores[0]:
            winner = 1
        else:
            winner = -1
        for game, action, player in positions:
            value = side_value(scores, winner, player)
            weight = 1.0 if player == winner else 0.0
            if holdout:
                hold_obs.append(np.asarray(encode_observation(game), dtype=np.float32))
                hold_act.append(action)
                hold_value.append(value)
                hold_weight.append(weight)
                hold_legal.append(game.legal_action_ids())
                continue
            use = game
            used_action = action
            if rng.random() < 0.5:
                perm = list(range(COLOR_COUNT))
                rng.shuffle(perm)
                use = game.recolor(perm)
                used_action = recolor_action(action, perm)
            train_obs.append(np.asarray(encode_observation(use), dtype=np.float32))
            train_act.append(used_action)
            train_value.append(value)
            train_weight.append(weight)
    print(f"  replayed {kept} rejected {rejected}")
    return (
        np.stack(train_obs),
        np.asarray(train_act, dtype=np.int64),
        np.asarray(train_value, dtype=np.float32),
        np.asarray(train_weight, dtype=np.float32),
        np.stack(hold_obs),
        np.asarray(hold_act, dtype=np.int64),
        np.asarray(hold_value, dtype=np.float32),
        np.asarray(hold_weight, dtype=np.float32),
        hold_legal,
    )


def decode_moves(raw) -> list[dict]:
    moves = []
    for item in raw:
        if isinstance(item, str):
            moves.append(json.loads(item))
        else:
            moves.append(item)
    return moves


def replay(deals, moves: list[dict], scores: list[int]) -> list[tuple[Game, int, int]] | None:
    game = Game()
    game.bag = [20] * COLOR_COUNT

    def load_deal(deal) -> None:
        factories = [0] * (FACTORY_COUNT * COLOR_COUNT)
        for factory, counts in enumerate(deal["factories"]):
            for color, count in enumerate(counts):
                factories[factory * COLOR_COUNT + color] = int(count)
        game.factories = factories
        game.bag = [int(count) for count in deal["bag"]]
        game.lid = [int(count) for count in deal["lid"]]

    load_deal(deals[0])
    game.current = int(moves[0]["player"])
    game.next_starter = game.current
    game.round = int(deals[0]["round"]) + 1
    positions: list[tuple[Game, int, int]] = []
    for move in moves:
        if game.over or int(move["player"]) != game.current:
            return None
        action = int(move["action"])
        positions.append((game.clone(), action, game.current))
        before = game.round
        try:
            game.apply(action)
        except RuntimeError:
            return None
        if not game.over and game.round != before:
            index = game.round - 1
            if index >= len(deals):
                return None
            load_deal(deals[index])
    if [game.scores[0], game.scores[1]] != scores:
        return None
    return positions


def side_value(scores: list[int], winner: int, player: int) -> float:
    mine = scores[player]
    other = scores[1 - player]
    margin = max(-1.0, min(1.0, (mine - other) / 50))
    if winner == player:
        win = 1.0
    elif winner == 1 - player:
        win = -1.0
    else:
        win = 0.0
    return 0.5 * win + 0.5 * margin


def train(
    net: Net,
    obs: np.ndarray,
    actions: np.ndarray,
    values: np.ndarray,
    weights: np.ndarray,
    lr: float,
    epochs: int,
) -> None:
    net.train()
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    obs_t = torch.from_numpy(obs)
    act_t = torch.from_numpy(actions)
    val_t = torch.from_numpy(values)
    w_t = torch.from_numpy(weights)
    count = obs_t.shape[0]
    steps = max(1, epochs * count // BATCH)
    for step in range(steps):
        pick = torch.randint(0, count, (BATCH,))
        logits, pred = net(obs_t[pick])
        ce = nn.functional.cross_entropy(logits, act_t[pick], reduction="none")
        mask = w_t[pick]
        policy_loss = (ce * mask).sum() / mask.sum().clamp(min=1)
        value_loss = nn.functional.mse_loss(pred, val_t[pick])
        loss = policy_loss + value_loss
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1)
        optimizer.step()
        if step == 0 or (step + 1) % 400 == 0 or step + 1 == steps:
            print(
                f"  step {step + 1}/{steps} loss {float(loss.detach()):.4f} "
                f"policy {float(policy_loss.detach()):.4f} value {float(value_loss.detach()):.4f}"
            )
    net.eval()


def holdout_score(
    net: Net,
    obs: np.ndarray,
    actions: np.ndarray,
    values: np.ndarray,
    weights: np.ndarray,
    legal: list[list[int]],
) -> tuple[float, float]:
    net.eval()
    hits = 0
    considered = 0
    mae = 0.0
    batch = 1024
    with torch.no_grad():
        for start in range(0, len(actions), batch):
            stop = min(len(actions), start + batch)
            logits, pred = net(torch.from_numpy(obs[start:stop]))
            logits_np = logits.numpy()
            pred_np = pred.numpy()
            for offset in range(stop - start):
                index = start + offset
                mae += abs(float(pred_np[offset]) - float(values[index]))
                if weights[index] < 0.5:
                    continue
                considered += 1
                allowed = legal[index]
                chosen = max(allowed, key=lambda action_id: float(logits_np[offset, action_id]))
                if chosen == int(actions[index]):
                    hits += 1
    if considered == 0:
        return 0.0, mae / max(1, len(actions))
    return hits / considered, mae / len(actions)


def write_pack(net: Net) -> None:
    net.eval()
    state = net.state_dict()
    blobs = [
        struct.pack("<iii", net.trunk[0].out_features, OBS_SIZE, ACTION_SPACE),
        _f32(state["trunk.0.weight"]),
        _f32(state["trunk.0.bias"]),
        _f32(state["trunk.2.weight"]),
        _f32(state["trunk.2.bias"]),
        _f32(state["policy.weight"]),
        _f32(state["policy.bias"]),
        _f32(state["value.weight"]),
        _f32(state["value.bias"]),
    ]
    raw = b"".join(blobs)
    _check_numpy_forward(net, raw)
    obs, legal, policy, value = _check_example(net)
    packed = base64.b64encode(raw).decode("ascii")
    lines = [
        "/** Trained prior for Alpha Azul v1.1. Written by python/azul_zero/train_faience.py. */",
        f"export const FAIENCE_HIDDEN = {net.trunk[0].out_features};",
        f"export const FAIENCE_PACKED = {json.dumps(packed)};",
        f"export const FAIENCE_CHECK_OBS: readonly number[] = [{_nums(obs)}];",
        f"export const FAIENCE_CHECK_LEGAL: readonly number[] = [{_nums(legal)}];",
        f"export const FAIENCE_CHECK_POLICY: readonly number[] = [{_nums(policy)}];",
        f"export const FAIENCE_CHECK_VALUE = {value:.8f};",
        "",
    ]
    PACK_PATH.write_text("\n".join(lines), encoding="utf-8")


def _f32(tensor: torch.Tensor) -> bytes:
    array = tensor.detach().cpu().contiguous().numpy().astype(np.float32)
    return array.tobytes()


def _nums(values) -> str:
    return ", ".join(f"{float(value):.7g}" for value in values)


def _check_numpy_forward(net: Net, raw: bytes) -> None:
    hidden, obs, actions = struct.unpack_from("<iii", raw, 0)
    offset = 12
    arrays = []
    for count in (
        hidden * obs,
        hidden,
        hidden * hidden,
        hidden,
        actions * hidden,
        actions,
        hidden,
        1,
    ):
        arrays.append(np.frombuffer(raw, dtype=np.float32, count=count, offset=offset).copy())
        offset += count * 4
    w1, b1, w2, b2, wp, bp, wv, bv = arrays
    probe = torch.zeros(1, OBS_SIZE)
    with torch.no_grad():
        logits, value = net(probe)
    hidden1 = np.maximum(0, probe.numpy() @ w1.reshape(hidden, obs).T + b1)
    hidden2 = np.maximum(0, hidden1 @ w2.reshape(hidden, hidden).T + b2)
    got_logits = hidden2 @ wp.reshape(actions, hidden).T + bp
    got_value = float(np.tanh(hidden2 @ wv + float(bv[0])).reshape(-1)[0])
    if not np.allclose(got_logits, logits.numpy(), atol=1e-5):
        raise RuntimeError("packed policy does not match the torch net")
    if abs(got_value - float(value.reshape(-1)[0])) > 1e-5:
        raise RuntimeError("packed value does not match the torch net")


def _check_example(net: Net) -> tuple[list[float], list[int], list[float], float]:
    table = pq.read_table(PARQUET, columns=["seed", "moves", "deals", "final"])
    for row in table.to_pylist():
        final = row["final"]
        if not final or not final["finished"] or int(row["seed"]) % HOLDOUT_MOD != 0:
            continue
        scores = [int(score) for score in final["scores"]]
        moves = decode_moves(row["moves"])
        positions = replay(row["deals"], moves, scores)
        if not positions or scores[0] == scores[1]:
            continue
        winner = 0 if scores[0] > scores[1] else 1
        for game, action, player in positions:
            if player != winner:
                continue
            obs = encode_observation(game)
            legal = game.legal_action_ids()
            if action not in legal:
                continue
            net.eval()
            with torch.no_grad():
                logits, value = net(torch.tensor([obs], dtype=torch.float32))
            logit = logits[0].numpy()
            picked = logit[np.asarray(legal, dtype=np.int64)]
            peak = float(picked.max())
            weights = np.exp(picked - peak)
            weights /= float(weights.sum())
            policy = [0.0] * ACTION_SPACE
            for action_id, probability in zip(legal, weights, strict=True):
                policy[int(action_id)] = float(probability)
            return obs, [int(action_id) for action_id in legal], policy, float(value)
    raise RuntimeError("no holdout position for the engine check")


if __name__ == "__main__":
    main()
