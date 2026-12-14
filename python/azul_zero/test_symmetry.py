"""Color relabeling is a symmetry of the rules and of the observation."""

from __future__ import annotations

from .rules import Game, choose_random, encode_observation, Rng, recolor_action


def main() -> None:
    game = Game.create(4)
    rng = Rng(11)
    for _ in range(40):
        if game.over or not game.legal_action_ids():
            break
        game.apply(choose_random(game, rng))
    identity = list(range(5))
    assert encode_observation(game.recolor(identity)) == encode_observation(game)
    perm = [2, 0, 4, 1, 3]
    inverse = [0] * 5
    for old, new in enumerate(perm):
        inverse[new] = old
    relabeled = game.recolor(perm)
    restored = relabeled.recolor(inverse)
    assert encode_observation(restored) == encode_observation(game)
    assert relabeled.tile_count() == game.tile_count() == 100
    mapped = {recolor_action(action_id, perm) for action_id in game.legal_action_ids()}
    assert mapped == set(relabeled.legal_action_ids())
    print("symmetry ok")


if __name__ == "__main__":
    main()
