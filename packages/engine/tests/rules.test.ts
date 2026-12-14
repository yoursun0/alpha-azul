import { describe, expect, it } from "vitest";
import {
  Game,
  chooseHeuristic,
  chooseRandom,
  decodeAction,
  encodeAction,
  floorPenalty,
  placementDetail,
  placementPoints,
  planRoundScore,
  snapshot,
  wallColumn,
  type ColorIndex,
  type FloorSlot,
} from "../src/index";
import { Rng } from "../src/rng";

function tile(color: ColorIndex): FloorSlot {
  return { kind: "tile", color };
}

describe("action ids", () => {
  it("round-trips every id in the 180-action space", () => {
    for (let id = 0; id < 180; id += 1) {
      expect(encodeAction(decodeAction(id))).toBe(id);
    }
    expect(encodeAction({ source: 5, color: 0, dest: 0 })).toBe(150);
    expect(wallColumn(1, 4)).toBe(0);
    expect(wallColumn(0, 0)).toBe(0);
  });
});

describe("scoring", () => {
  it("scores an isolated tile as 1", () => {
    const wall = new Uint8Array(50);
    wall[2 * 5 + 2] = 1;
    expect(placementPoints(wall, 0, 2, 2)).toBe(1);
  });

  it("scores a horizontal run and adds a vertical run", () => {
    const wall = new Uint8Array(50);
    wall[2 * 5 + 0] = 1;
    wall[2 * 5 + 1] = 1;
    wall[2 * 5 + 2] = 1;
    wall[1 * 5 + 2] = 1;
    expect(placementPoints(wall, 0, 2, 2)).toBe(5);
    const detail = placementDetail(wall, 0, 2, 2);
    expect(detail.horizontal).toEqual([0, 1, 2]);
    expect(detail.vertical).toEqual([1, 2]);
    expect(detail.points).toBe(5);
  });

  it("plans the same score resolveRound will pay", () => {
    const game = Game.create(1);
    game.returnOffersToBag();
    game.markerInCenter = false;
    game.scores[0] = 3;
    game.lineCount[0] = 1;
    game.lineColor[0] = 0;
    game.floor[0] = [tile(1)];
    const beats = planRoundScore(game);
    expect(beats.map((beat) => beat.kind)).toEqual(["place", "floor"]);
    expect(beats[0].points).toBe(1);
    expect(beats[1]).toMatchObject({ kind: "floor", points: 1, scoreAfter: 3 });
    const resolved = game.clone();
    resolved.resolveRound();
    expect(resolved.scores[0]).toBe(3);
    expect(resolved.scores[1]).toBe(0);
  });

  it("uses the rulebook floor penalties, including four tiles plus the marker", () => {
    expect(floorPenalty(0)).toBe(0);
    expect(floorPenalty(5)).toBe(8);
    expect(floorPenalty(7)).toBe(14);
  });

  it("clamps a floor penalty at zero", () => {
    const game = Game.create(3);
    game.returnOffersToBag();
    game.markerInCenter = false;
    game.scores[0] = 2;
    game.floor[0] = [tile(0), { kind: "marker" }, tile(1), tile(2), tile(3)];
    game.center[1] = 1;
    game.bag[1] -= 1;
    const before = game.tileCount();
    const id = encodeAction({ source: 5, color: 1, dest: 1 });
    expect(game.isLegal(id)).toBe(true);
    game.apply(id);
    expect(game.scores[0]).toBe(0);
    expect(game.lineCount[1]).toBe(1);
    expect(game.floor[0]).toEqual([]);
    expect(game.tileCount()).toBe(before);
  });

  it("places the start marker on the floor before overflow tiles", () => {
    const game = Game.create(4);
    game.returnOffersToBag();
    game.center[0] = 3;
    game.center[1] = 1;
    game.bag[0] -= 3;
    game.bag[1] -= 1;
    const id = encodeAction({ source: 5, color: 0, dest: 0 });
    game.apply(id);
    expect(game.lineCount[0]).toBe(1);
    expect(game.lineColor[0]).toBe(0);
    expect(game.floor[0]).toEqual([{ kind: "marker" }, tile(0), tile(0)]);
    expect(game.markerInCenter).toBe(false);
    expect(game.nextStarter).toBe(0);
  });

  it("drops tiles past a full floor into the lid with no extra penalty", () => {
    const game = Game.create(5);
    game.returnOffersToBag();
    game.markerInCenter = false;
    game.floor[0] = [tile(0), tile(0), tile(0), tile(0), tile(0), tile(0), tile(0)];
    game.center[2] = 3;
    game.center[3] = 1;
    game.bag[2] -= 3;
    game.bag[3] -= 1;
    const beforeLid = game.lid[2];
    game.apply(encodeAction({ source: 5, color: 2, dest: 5 }));
    expect(game.lid[2]).toBe(beforeLid + 3);
    expect(game.floor[0]).toHaveLength(7);
  });

  it("refuses a pattern line whose wall row already has that color", () => {
    const game = Game.create(6);
    game.returnOffersToBag();
    game.markerInCenter = false;
    game.wall[0] = 1;
    game.bag[0] -= 1;
    game.center[0] = 1;
    const legal = game.legalActionIds().map(decodeAction);
    const color0 = legal.filter((action) => action.color === 0 && action.source === 5);
    expect(color0.some((action) => action.dest === 0)).toBe(false);
    expect(color0.some((action) => action.dest === 1)).toBe(true);
    expect(color0.some((action) => action.dest === 5)).toBe(true);
  });

  it("moves leftover factory tiles to the center", () => {
    const game = Game.create(7);
    game.returnOffersToBag();
    game.markerInCenter = false;
    game.factories[0] = 2;
    game.factories[1] = 2;
    game.bag[0] -= 2;
    game.bag[1] -= 2;
    game.apply(encodeAction({ source: 0, color: 0, dest: 5 }));
    expect(game.factories[0]).toBe(0);
    expect(game.factories[1]).toBe(0);
    expect(game.center[1]).toBe(2);
    expect(game.floor[0]).toEqual([tile(0), tile(0)]);
  });

  it("ends the game after a completed wall row and pays the row bonus", () => {
    const game = Game.create(8);
    game.returnOffersToBag();
    game.markerInCenter = false;
    for (let col = 1; col < 5; col += 1) {
      game.wall[col] = 1;
      game.bag[col] -= 1;
    }
    game.lineCount[0] = 1;
    game.lineColor[0] = 0;
    game.bag[0] -= 1;
    game.center[1] = 1;
    game.bag[1] -= 1;
    game.apply(encodeAction({ source: 5, color: 1, dest: 4 }));
    expect(game.over).toBe(true);
    expect(game.winner).toBe(0);
    expect(game.scores[0]).toBe(7);
    expect(game.completeRows(0)).toBe(1);
  });

  it("breaks score ties by complete rows, then shares the win", () => {
    const tiedRows = Game.create(9);
    tiedRows.scores[0] = 5;
    tiedRows.scores[1] = 7;
    for (let col = 0; col < 5; col += 1) tiedRows.wall[col] = 1;
    tiedRows.forceEnd();
    expect(tiedRows.scores[0]).toBe(7);
    expect(tiedRows.scores[1]).toBe(7);
    expect(tiedRows.winner).toBe(0);

    const shared = Game.create(10);
    shared.scores[0] = 4;
    shared.scores[1] = 4;
    shared.forceEnd();
    expect(shared.winner).toBe("shared");

    const higherScore = Game.create(11);
    higherScore.scores[0] = 1;
    higherScore.scores[1] = 10;
    for (let col = 0; col < 5; col += 1) higherScore.wall[col] = 1;
    higherScore.forceEnd();
    expect(higherScore.winner).toBe(1);
  });

  it("refills from the lid when the bag runs out mid-draw", () => {
    const game = Game.create(12);
    game.returnOffersToBag();
    game.setBagAndLid([2, 0, 0, 0, 0], [0, 6, 0, 0, 0]);
    game.refillFactories();
    expect(Array.from(game.factories)).toEqual([
      2, 2, 0, 0, 0,
      0, 4, 0, 0, 0,
      0, 0, 0, 0, 0,
      0, 0, 0, 0, 0,
      0, 0, 0, 0, 0,
    ]);
    expect(Array.from(game.bag)).toEqual([0, 0, 0, 0, 0]);
    expect(Array.from(game.lid)).toEqual([0, 0, 0, 0, 0]);
  });
});

describe("invariants", () => {
  it("stageDraft plus resolveRound matches apply", () => {
    const left = Game.create(42);
    const right = Game.create(42);
    const rng = new Rng(7);
    let guard = 0;
    while (!left.over && guard < 500) {
      const ids = left.legalActionIds();
      if (ids.length === 0) break;
      const id = ids[rng.int(ids.length)];
      const staged = right.clone();
      const roundOver = staged.stageDraft(id);
      if (roundOver) {
        const beats = planRoundScore(staged);
        const paid = [staged.scores[0], staged.scores[1]];
        for (const beat of beats) paid[beat.player] = beat.scoreAfter;
        staged.resolveRound();
        expect(staged.scores[0]).toBe(paid[0]);
        expect(staged.scores[1]).toBe(paid[1]);
      }
      left.apply(id);
      if (right.stageDraft(id)) right.resolveRound();
      expect(snapshot(right)).toEqual(snapshot(left));
      guard += 1;
    }
    expect(left.over).toBe(true);
  });

  it("keeps 100 tiles across random games and does not leak through clone", () => {
    for (let seed = 0; seed < 200; seed += 1) {
      const game = Game.create(seed + 20);
      const twin = game.clone();
      const rng = new Rng(seed + 99);
      let guard = 0;
      while (!game.over && game.round <= 12 && guard < 400) {
        const ids = game.legalActionIds();
        if (ids.length === 0) break;
        expect(game.tileCount()).toBe(100);
        game.apply(ids[rng.int(ids.length)]);
        guard += 1;
      }
      expect(game.tileCount()).toBe(100);
      expect(twin.tileCount()).toBe(100);
      expect(twin.round).toBe(1);
      expect(twin.scores[0]).toBe(0);
    }
  });

  it("lets the greedy player beat random play", () => {
    let wins = 0;
    for (let seed = 0; seed < 100; seed += 1) {
      const game = Game.create(1000 + seed);
      const rng = new Rng(5000 + seed);
      const greedySeat = (seed % 2) as 0 | 1;
      let guard = 0;
      while (!game.over && game.round <= 20 && guard < 500) {
        const ids = game.legalActionIds();
        if (ids.length === 0) {
          game.forceEnd();
          break;
        }
        const id = game.current === greedySeat ? chooseHeuristic(game, rng) : chooseRandom(game, rng);
        game.apply(id);
        guard += 1;
      }
      if (!game.over) game.forceEnd();
      if (game.winner === greedySeat) wins += 1;
    }
    expect(wins).toBeGreaterThanOrEqual(90);
  });
});
