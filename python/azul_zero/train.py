"""Warm-start from MCTS, then a short PUCT self-play loop with arena gating."""

from __future__ import annotations

import copy
import pickle
import random
import time
from pathlib import Path

import torch
from torch import nn

from .net import Net
from .rules import (
    COLOR_COUNT,
    OBS_SIZE,
    Game,
    Rng,
    choose_heuristic,
    encode_observation,
    recolor_policy,
    side_result,
)
from .search import policy_from_visits, search

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = ROOT / "checkpoints"
PUBLIC_ONNX = ROOT / "packages" / "web" / "public" / "model.onnx"
BUFFER_PATH = ROOT / "data" / "warmstart.pkl"

Sample = tuple[Game, list[float], float]


def main() -> None:
    torch.manual_seed(7)
    random.seed(7)
    net = Net()
    buffer: list[Sample] = []

    print("warm-start from search")
    started = time.time()
    for index in range(8):
        samples = play_game(net=None, seed=100 + index, sims=200, noise=False, temperature_moves=8)
        buffer.extend(samples)
        print(f"  game {index + 1} positions {len(samples)} buffer {len(buffer)} {time.time() - started:.1f}s")

    BUFFER_PATH.parent.mkdir(parents=True, exist_ok=True)
    BUFFER_PATH.write_bytes(pickle.dumps(buffer))
    loss = train(net, buffer, steps=500, batch=64)
    peaks = [max(policy) for _game, policy, _z in buffer]
    print(
        f"warm-start loss {loss:.4f} mean target peak {sum(peaks) / len(peaks):.3f} "
        f"train match {match_rate(net, buffer):.2f}"
    )
    best = copy.deepcopy(net)
    warm = copy.deepcopy(net)
    save_onnx(best, CHECKPOINT_DIR / "best.onnx")
    warm_score = arena_vs_heuristic(warm, games=8, sims=24)
    print(f"warm-start vs greedy {warm_score:.2f}")
    kept_score = warm_score
    promoted = False

    for iteration in range(2):
        print(f"self-play iteration {iteration + 1}")
        fresh: list[Sample] = []
        for index in range(2):
            samples = play_game(
                net=best,
                seed=500 + iteration * 10 + index,
                sims=24,
                noise=True,
                temperature_moves=10,
            )
            fresh.extend(samples)
            print(f"  game {index + 1} positions {len(samples)}")
        buffer.extend(fresh)
        buffer = buffer[-3000:]
        candidate = copy.deepcopy(best)
        train(candidate, buffer, steps=40, batch=64)
        score = arena(candidate, best, games=6, sims=24)
        print(f"  arena vs best {score:.2f}")
        if score >= 0.55:
            candidate_score = arena_vs_heuristic(candidate, games=4, sims=24)
            print(f"  candidate vs greedy {candidate_score:.2f}")
            if candidate_score + 1e-9 >= kept_score:
                best = candidate
                kept_score = candidate_score
                promoted = True
                print("  promoted")
            else:
                print("  kept previous best")
        else:
            print("  kept previous best")

    if promoted:
        final_score = arena_vs_heuristic(best, games=8, sims=24)
        print(f"best vs greedy {final_score:.2f}")
        if final_score + 1e-9 < warm_score:
            best = warm
            print("restored warm-start checkpoint")
    else:
        print(f"best vs greedy {warm_score:.2f}")
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(best.state_dict(), CHECKPOINT_DIR / "best.pt")
    onnx_path = save_onnx(best, CHECKPOINT_DIR / "best.onnx")
    PUBLIC_ONNX.parent.mkdir(parents=True, exist_ok=True)
    PUBLIC_ONNX.write_bytes(onnx_path.read_bytes())
    print(f"wrote {PUBLIC_ONNX}")


def play_game(
    net: Net | None,
    seed: int,
    sims: int,
    noise: bool,
    temperature_moves: int,
) -> list[Sample]:
    game = Game.create(seed)
    rng = Rng(seed ^ 0xA5A5)
    records: list[tuple[Game, list[float], int]] = []
    ply = 0
    while not game.over and game.round <= 20 and ply < 220:
        if not game.legal_action_ids():
            game.force_end()
            break
        evaluate = None if net is None else (lambda state, model=net: evaluate_net(model, state))
        moves, best = search(
            game,
            sims=sims,
            seed=seed * 20 + ply + 3,
            evaluate=evaluate,
            noise=(0.5, 0.25) if noise else None,
        )
        visit_policy = policy_from_visits(moves, 0.0)
        records.append((game.clone(), visit_policy, game.current))
        temperature = 1.0 if ply < temperature_moves else 0.0
        action = sample_policy(policy_from_visits(moves, temperature), rng) if temperature > 0 else best
        game.apply(action)
        ply += 1
    if not game.over:
        game.force_end()
    return [(position, policy, side_result(game.winner, player)) for position, policy, player in records]


def evaluate_net(net: Net, game: Game) -> tuple[list[float], float]:
    net.eval()
    with torch.no_grad():
        obs = torch.tensor([encode_observation(game)], dtype=torch.float32)
        logits, value = net(obs)
        policy = torch.softmax(logits, dim=-1)[0].tolist()
        return policy, float(value.reshape(-1)[0])


def sample_policy(policy: list[float], rng: Rng) -> int:
    roll = rng.float()
    total = 0.0
    for action_id, probability in enumerate(policy):
        total += probability
        if roll <= total:
            return action_id
    return max(range(len(policy)), key=lambda index: policy[index])


def train(net: Net, buffer: list[Sample], steps: int, batch: int) -> float:
    net.train()
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    last = 0.0
    for _step in range(steps):
        picks = [buffer[random.randrange(len(buffer))] for _ in range(batch)]
        obs_rows: list[list[float]] = []
        policies: list[list[float]] = []
        outcomes: list[float] = []
        for position, policy, result in picks:
            perm = list(range(COLOR_COUNT))
            random.shuffle(perm)
            obs_rows.append(encode_observation(position.recolor(perm)))
            policies.append(recolor_policy(policy, perm))
            outcomes.append(result)
        obs = torch.tensor(obs_rows, dtype=torch.float32)
        target = torch.tensor(policies, dtype=torch.float32)
        outcome_target = torch.tensor(outcomes, dtype=torch.float32)
        logits, value = net(obs)
        log_probs = torch.log_softmax(logits, dim=-1)
        policy_loss = -(target * log_probs).sum(dim=-1).mean()
        value_loss = nn.functional.mse_loss(value, outcome_target)
        loss = policy_loss + value_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        last = float(loss.detach())
    net.eval()
    return last


def match_rate(net: Net, buffer: list[Sample]) -> float:
    checked = buffer[:48]
    if not checked:
        return 0.0
    hits = 0
    for position, policy, _result in checked:
        predicted, _value = evaluate_net(net, position)
        legal = position.legal_action_ids()
        target = max(legal, key=lambda action_id: policy[action_id])
        chosen = max(legal, key=lambda action_id: predicted[action_id])
        hits += chosen == target
    return hits / len(checked)


def arena(candidate: Net, incumbent: Net, games: int, sims: int) -> float:
    score = 0.0
    for index in range(games):
        first = candidate if index % 2 == 0 else incumbent
        second = incumbent if index % 2 == 0 else candidate
        winner = play_net_game(first, second, seed=900 + index, sims=sims)
        if winner == "shared":
            score += 0.5
        elif (winner == 0 and index % 2 == 0) or (winner == 1 and index % 2 == 1):
            score += 1
    return score / games


def arena_vs_heuristic(net: Net, games: int, sims: int) -> float:
    score = 0.0
    for index in range(games):
        net_seat = index % 2
        winner = play_net_vs_heuristic(net, net_seat, seed=1200 + index, sims=sims)
        if winner == "shared":
            score += 0.5
        elif winner == net_seat:
            score += 1
    return score / games


def play_net_game(first: Net, second: Net, seed: int, sims: int) -> int | str | None:
    game = Game.create(seed)
    ply = 0
    while not game.over and game.round <= 20 and ply < 220:
        if not game.legal_action_ids():
            game.force_end()
            break
        model = first if game.current == 0 else second
        _moves, best = search(
            game,
            sims=sims,
            seed=seed + ply + 11,
            evaluate=lambda state, model=model: evaluate_net(model, state),
        )
        game.apply(best)
        ply += 1
    if not game.over:
        game.force_end()
    return game.winner


def play_net_vs_heuristic(net: Net, net_seat: int, seed: int, sims: int) -> int | str | None:
    game = Game.create(seed)
    rng = Rng(seed + 17)
    ply = 0
    while not game.over and game.round <= 20 and ply < 220:
        if not game.legal_action_ids():
            game.force_end()
            break
        if game.current == net_seat:
            _moves, action = search(
                game,
                sims=sims,
                seed=seed + ply + 19,
                evaluate=lambda state, model=net: evaluate_net(model, state),
            )
        else:
            action = choose_heuristic(game, rng)
        game.apply(action)
        ply += 1
    if not game.over:
        game.force_end()
    return game.winner


def save_onnx(net: Net, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    net.eval()
    dummy = torch.zeros(1, OBS_SIZE)
    torch.onnx.export(
        net,
        (dummy,),
        str(path),
        input_names=["obs"],
        output_names=["policy", "value"],
        dynamo=False,
        opset_version=17,
    )
    return path


if __name__ == "__main__":
    main()
