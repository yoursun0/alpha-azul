"""See if a net trained on greedy games, then MCTS labels, can beat the greedy player."""

from __future__ import annotations

import pickle
import random

import torch

from azul_zero.net import Net
from azul_zero.rules import Game, Rng, choose_heuristic, encode_observation, side_result
from azul_zero.train import BUFFER_PATH, arena_vs_heuristic, evaluate_net

def heuristic_games(games: int) -> list:
    samples = []
    for seed in range(games):
        game = Game.create(3_000 + seed)
        rng = Rng(40 + seed)
        records: list[tuple[Game, list[float], int]] = []
        ply = 0
        while not game.over and game.round <= 20 and ply < 220:
            if not game.legal_action_ids():
                game.force_end()
                break
            action = choose_heuristic(game, rng)
            policy = [0.0] * 180
            policy[action] = 1.0
            records.append((game.clone(), policy, game.current))
            game.apply(action)
            ply += 1
        if not game.over:
            game.force_end()
        for position, policy, player in records:
            samples.append((position, policy, side_result(game.winner, player)))
    return samples


def fit(net: Net, samples: list, steps: int, lr: float) -> float:
    net.train()
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
    last = 0.0
    for _step in range(steps):
        picks = [samples[random.randrange(len(samples))] for _ in range(128)]
        obs = torch.tensor([encode_observation(item[0]) for item in picks], dtype=torch.float32)
        target = torch.tensor([item[1] for item in picks], dtype=torch.float32)
        value_target = torch.tensor([item[2] for item in picks], dtype=torch.float32)
        logits, value = net(obs)
        policy_loss = -(target * torch.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
        loss = policy_loss + torch.nn.functional.mse_loss(value, value_target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        last = float(loss.detach())
    net.eval()
    return last


def holdout_match(net: Net, samples: list) -> float:
    hits = 0
    for position, policy, _result in samples[:80]:
        predicted, _value = evaluate_net(net, position)
        legal = position.legal_action_ids()
        target = max(legal, key=lambda action_id: policy[action_id])
        chosen = max(legal, key=lambda action_id: predicted[action_id])
        hits += chosen == target
    return hits / min(80, len(samples))


def main() -> None:
    random.seed(1)
    torch.manual_seed(1)
    teacher = heuristic_games(40)
    print(f"greedy games positions {len(teacher)}")
    net = Net()
    loss = fit(net, teacher, steps=800, lr=3e-3)
    fresh = heuristic_games(4)
    print(f"after greedy labels loss {loss:.3f} train match {holdout_match(net, teacher):.2f} fresh match {holdout_match(net, fresh):.2f}")
    print(f"search vs greedy {arena_vs_heuristic(net, games=6, sims=32):.2f}")
    mcts = pickle.loads(BUFFER_PATH.read_bytes())
    loss = fit(net, mcts, steps=250, lr=1e-3)
    print(f"after mcts labels loss {loss:.3f} search vs greedy {arena_vs_heuristic(net, games=6, sims=32):.2f}")


if __name__ == "__main__":
    main()
