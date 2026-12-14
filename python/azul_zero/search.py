"""UCT with greedy rollouts, and PUCT when a network evaluates leaves."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .rules import (
    ACTION_SPACE,
    ROLLOUT_ROUND_CAP,
    Game,
    Rng,
    choose_heuristic,
    choose_random,
    outcome,
)


@dataclass
class Edge:
    action_id: int
    prior: float
    visits: int = 0
    value_sum: float = 0.0


@dataclass
class Node:
    game: Game
    to_move: int
    expanded: bool = False
    edges: list[Edge] = field(default_factory=list)
    children: list[Node | None] = field(default_factory=list)


@dataclass
class SearchMove:
    action_id: int
    visits: int
    q: float
    prior: float


def search(
    root_game: Game,
    sims: int,
    seed: int,
    evaluate=None,
    noise: tuple[float, float] | None = None,
    c: float | None = None,
) -> tuple[list[SearchMove], int]:
    rng = Rng(seed & 0xFFFFFFFF)
    explore = 1.5 if evaluate is not None else 1.25
    if c is not None:
        explore = c
    root = Node(game=root_game.clone(), to_move=root_game.current)
    expand(root, evaluate)
    if noise and root.edges:
        mix_noise(root, noise[0], noise[1], rng)
    if root.edges:
        for _ in range(sims):
            simulate(root, rng, evaluate, explore)
    moves = [
        SearchMove(
            edge.action_id,
            edge.visits,
            0.0 if edge.visits == 0 else edge.value_sum / edge.visits,
            edge.prior,
        )
        for edge in root.edges
    ]
    moves.sort(key=lambda move: (-move.visits, -move.q, move.action_id))
    best = moves[0].action_id if moves else -1
    return moves, best


def policy_from_visits(moves: list[SearchMove], temperature: float) -> list[float]:
    policy = [0.0] * ACTION_SPACE
    if not moves:
        return policy
    if temperature <= 1e-6:
        best = max(move.visits for move in moves)
        leaders = [move.action_id for move in moves if move.visits == best]
        share = 1 / len(leaders)
        for action_id in leaders:
            policy[action_id] = share
        return policy
    total = 0.0
    for move in moves:
        weight = move.visits ** (1 / temperature)
        policy[move.action_id] = weight
        total += weight
    if total > 0:
        policy = [value / total for value in policy]
    return policy


def simulate(node: Node, rng: Rng, evaluate, c: float) -> float:
    if node.game.over or node.game.round > ROLLOUT_ROUND_CAP:
        return terminal(node.game, node.to_move)
    if not node.expanded:
        value = expand(node, evaluate)
        if evaluate is not None:
            return terminal(node.game, node.to_move) if value is None else value
        return rollout(node.game, node.to_move, rng)
    if not node.edges:
        return terminal(node.game, node.to_move)
    parent_visits = max(1, sum(edge.visits for edge in node.edges))
    best_score = float("-inf")
    tied: list[int] = []
    for index, edge in enumerate(node.edges):
        score = puct(edge, parent_visits, c) if evaluate is not None else uct(edge, parent_visits, c)
        if score > best_score + 1e-9:
            best_score = score
            tied = [index]
        elif abs(score - best_score) <= 1e-9:
            tied.append(index)
    chosen = tied[rng.int(len(tied))]
    edge = node.edges[chosen]
    child = node.children[chosen]
    if child is None:
        nxt = node.game.clone()
        nxt.apply(edge.action_id)
        child = Node(game=nxt, to_move=nxt.current)
        node.children[chosen] = child
    child_value = simulate(child, rng, evaluate, c)
    for_mover = child_value if child.to_move == node.to_move else -child_value
    edge.visits += 1
    edge.value_sum += for_mover
    return for_mover


def expand(node: Node, evaluate) -> float | None:
    if node.expanded:
        return None
    ids = node.game.legal_action_ids()
    value = None
    priors = [0.0] * len(ids)
    if evaluate is not None and ids and not node.game.over:
        policy, value = evaluate(node.game)
        priors = mask_policy(policy, ids)
    elif ids:
        priors = [1 / len(ids)] * len(ids)
    node.edges = [Edge(action_id, prior) for action_id, prior in zip(ids, priors)]
    node.children = [None] * len(ids)
    node.expanded = True
    return value


def mask_policy(policy: list[float], ids: list[int]) -> list[float]:
    masked = [max(0.0, policy[action_id]) for action_id in ids]
    total = sum(masked)
    if total <= 0:
        return [1 / len(ids)] * len(ids)
    return [value / total for value in masked]


def uct(edge: Edge, parent_visits: int, c: float) -> float:
    if edge.visits == 0:
        return math.inf
    q = edge.value_sum / edge.visits
    return q + c * math.sqrt(math.log(parent_visits) / edge.visits)


def puct(edge: Edge, parent_visits: int, c: float) -> float:
    q = 0.0 if edge.visits == 0 else edge.value_sum / edge.visits
    return q + (c * edge.prior * math.sqrt(parent_visits)) / (1 + edge.visits)


def rollout(game: Game, perspective: int, rng: Rng) -> float:
    copy = game.clone()
    guard = 0
    while not copy.over and copy.round <= ROLLOUT_ROUND_CAP and guard < 400:
        action_id = choose_random(copy, rng) if rng.float() < 0.15 else choose_heuristic(copy, rng)
        copy.apply(action_id)
        guard += 1
    return terminal(copy, perspective)


def terminal(game: Game, perspective: int) -> float:
    if game.over:
        return outcome(game, perspective)
    copy = game.clone()
    copy.force_end()
    return outcome(copy, perspective)


def mix_noise(node: Node, alpha: float, epsilon: float, rng: Rng) -> None:
    noise = dirichlet([alpha] * len(node.edges), rng)
    for index, edge in enumerate(node.edges):
        edge.prior = (1 - epsilon) * edge.prior + epsilon * noise[index]


def gamma_sample(shape: float, rng: Rng) -> float:
    if shape < 1:
        return gamma_sample(shape + 1, rng) * max(rng.float(), 1e-12) ** (1 / shape)
    d = shape - 1 / 3
    c = 1 / math.sqrt(9 * d)
    while True:
        x = normal(rng)
        v = 1 + c * x
        if v <= 0:
            continue
        v = v * v * v
        u = rng.float()
        if u < 1 - 0.0331 * (x * x) * (x * x):
            return d * v
        if math.log(max(u, 1e-12)) < 0.5 * x * x + d * (1 - v + math.log(v)):
            return d * v


def normal(rng: Rng) -> float:
    u1 = max(rng.float(), 1e-12)
    u2 = rng.float()
    return math.sqrt(-2 * math.log(u1)) * math.cos(math.pi * 2 * u2)


def dirichlet(alpha: list[float], rng: Rng) -> list[float]:
    samples = [gamma_sample(shape, rng) for shape in alpha]
    total = sum(samples)
    return [value / total for value in samples]
