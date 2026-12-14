"""Replay the TypeScript fixture."""

from __future__ import annotations

import json
from pathlib import Path

from .rules import ACTION_SPACE, OBS_SIZE, Game, mulberry_next


def main() -> None:
    path = Path(__file__).resolve().parents[2] / "fixtures" / "contract.json"
    contract = json.loads(path.read_text(encoding="utf-8"))
    assert contract["actionSpace"] == ACTION_SPACE
    assert contract["obsSize"] == OBS_SIZE

    state = contract["rng"]["seed"]
    for expected in contract["rng"]["rolls"]:
        state, roll = mulberry_next(state)
        if roll != expected:
            raise SystemExit(f"rng mismatch got {roll} expected {expected}")

    refill = Game.create(1)
    refill.return_offers_to_bag()
    refill.set_bag_and_lid([2, 0, 0, 0, 0], [0, 6, 0, 0, 0])
    if refill.rng != contract["refill"]["rngBefore"]:
        raise SystemExit(f"refill rng {refill.rng} != {contract['refill']['rngBefore']}")
    refill.refill_factories()
    if refill.factories != contract["refill"]["factories"]:
        raise SystemExit(f"factories {refill.factories} != {contract['refill']['factories']}")
    if refill.bag != contract["refill"]["bag"] or refill.lid != contract["refill"]["lid"]:
        raise SystemExit("bag/lid mismatch after refill")

    game = Game.create(contract["game"]["seed"])
    compare(game, contract["game"]["ply"][0], 0)
    for ply, action_id in enumerate(contract["game"]["actions"], start=1):
        game.apply(action_id)
        compare(game, contract["game"]["ply"][ply], ply)
    print(f"contract ok: {len(contract['game']['actions'])} plies")


def compare(game: Game, snap: dict, ply: int) -> None:
    if game.factories != snap["factories"]:
        raise SystemExit(f"ply {ply} factories")
    if game.center != snap["center"]:
        raise SystemExit(f"ply {ply} center")
    if game.marker_in_center != snap["markerInCenter"]:
        raise SystemExit(f"ply {ply} marker")
    if game.line_color != snap["lineColor"] or game.line_count != snap["lineCount"]:
        raise SystemExit(f"ply {ply} lines")
    if game.wall != snap["wall"]:
        raise SystemExit(f"ply {ply} wall")
    if game.scores != snap["scores"]:
        raise SystemExit(f"ply {ply} scores {game.scores} != {snap['scores']}")
    if game.bag != snap["bag"] or game.lid != snap["lid"]:
        raise SystemExit(f"ply {ply} supply")
    if game.current != snap["current"] or game.next_starter != snap["nextStarter"]:
        raise SystemExit(f"ply {ply} turn")
    if game.round != snap["round"] or game.over != snap["over"] or game.winner != snap["winner"]:
        raise SystemExit(f"ply {ply} status {game.over} {game.winner} round {game.round}")
    if game.rng != snap["rng"] or game.tile_count() != snap["tileCount"]:
        raise SystemExit(f"ply {ply} rng/tiles")
    from .rules import encode_observation

    obs = encode_observation(game)
    for index, (got, expected) in enumerate(zip(obs, snap["obs"])):
        if abs(got - expected) > 1e-5:
            raise SystemExit(f"ply {ply} obs[{index}] {got} != {expected}")


if __name__ == "__main__":
    main()
