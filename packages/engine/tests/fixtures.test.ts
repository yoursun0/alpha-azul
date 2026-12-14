import { mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import {
  ACTION_SPACE,
  Game,
  OBS_SIZE,
  chooseRandom,
  encodeObservation,
  mulberryNext,
  snapshot,
} from "../src/index";
import { Rng } from "../src/rng";

const here = path.dirname(fileURLToPath(import.meta.url));
const fixturePath = path.resolve(here, "../../../fixtures/contract.json");

describe("fixtures", () => {
  it("writes the rules contract the Python engine replays", () => {
    const rolls: number[] = [];
    let state = 1;
    for (let i = 0; i < 8; i += 1) {
      const step = mulberryNext(state);
      state = step.state;
      rolls.push(step.roll);
    }

    const refill = Game.create(1);
    refill.returnOffersToBag();
    refill.setBagAndLid([2, 0, 0, 0, 0], [0, 6, 0, 0, 0]);
    const refillRng = refill.rng;
    refill.refillFactories();

    const game = Game.create(1);
    const ply = [snapshot(game)];
    const actions: number[] = [];
    const rng = new Rng(99);
    let guard = 0;
    while (!game.over && game.round <= 8 && guard < 80) {
      const ids = game.legalActionIds();
      if (ids.length === 0) break;
      const id = chooseRandom(game, rng);
      actions.push(id);
      game.apply(id);
      ply.push(snapshot(game));
      guard += 1;
    }

    const opened = Game.create(4);
    const own = encodeObservation(opened, 0);
    const opp = encodeObservation(opened, 1);

    const contract = {
      actionSpace: ACTION_SPACE,
      obsSize: OBS_SIZE,
      rng: { seed: 1, rolls },
      refill: {
        rngBefore: refillRng,
        factories: Array.from(refill.factories),
        bag: Array.from(refill.bag),
        lid: Array.from(refill.lid),
      },
      perspectivesDiffer: own.some((value, index) => value !== opp[index]),
      game: {
        seed: 1,
        actionSeed: 99,
        actions,
        ply,
      },
    };

    mkdirSync(path.dirname(fixturePath), { recursive: true });
    writeFileSync(fixturePath, JSON.stringify(contract));
    expect(contract.obsSize).toBe(249);
    expect(contract.game.ply[0].tileCount).toBe(100);
    expect(contract.perspectivesDiffer).toBe(true);
  });
});
