import { describe, expect, it } from "vitest";
import {
  ALPHA_WEIGHTS,
  FAIENCE_CHECK_LEGAL,
  FAIENCE_CHECK_OBS,
  FAIENCE_CHECK_POLICY,
  FAIENCE_CHECK_VALUE,
  FAIENCE_HIDDEN,
  Game,
  chooseAlpha,
  chooseHeuristic,
  evaluate,
  faienceForward,
  projectedScores,
} from "../src/index";
import { matchChooser } from "../src/selfplay";
import { Rng } from "../src/rng";
import type { EvalWeights } from "../src/eval";

const SIGN_WEIGHTS: EvalWeights = {
  ...ALPHA_WEIGHTS,
  row: 10,
  col: 10,
  color: 10,
  progress: 10,
  denial: 0,
  floorExtra: 0,
  race: 0,
  tempo: 0,
  initiative: 0,
  top: 0,
  middle: 0,
  focus: 0,
};

describe("alpha azul", () => {
  it("projects full lines the way the round resolves", () => {
    const game = Game.create(1);
    game.lineCount[0] = 1;
    game.lineColor[0] = 0;
    game.lineCount[1] = 2;
    game.lineColor[1] = 4;
    game.floor[0] = [{ kind: "tile", color: 1 }];
    const projected = projectedScores(game);
    const copy = game.clone();
    copy.resolveRound();
    expect(copy.scores[0]).toBe(projected[0]);
    expect(copy.scores[1]).toBe(projected[1]);
    expect(projected[0]).toBe(2);
  });

  it("includes the end-of-game bonus once a row is completed by a full line", () => {
    const game = Game.create(2);
    for (let col = 1; col < 5; col += 1) game.wall[col] = 1;
    game.lineCount[0] = 1;
    game.lineColor[0] = 0;
    const projected = projectedScores(game);
    const copy = game.clone();
    copy.resolveRound();
    expect(copy.scores[0]).toBe(projected[0]);
    expect(projected[0]).toBe(7);
    expect(copy.over).toBe(true);
  });

  it("is antisymmetric for the two seats", () => {
    const game = Game.create(3);
    expect(evaluate(game, 0) + evaluate(game, 1)).toBe(0);
  });

  it("keeps a same-seat continuation in that seat's favor", () => {
    const game = Game.create(4);
    game.returnOffersToBag();
    game.factories.fill(0);
    game.center.fill(0);
    game.center[1] = 1;
    game.markerInCenter = false;
    game.nextStarter = 0;
    game.current = 0;
    game.bag.fill(0);
    game.lid.fill(0);
    game.bag[0] = 20;
    for (let col = 1; col < 5; col += 1) game.wall[col] = 1;
    const shallow = chooseAlpha(game, { maxDepth: 1, beam: 16, weights: SIGN_WEIGHTS, table: false });
    const result = chooseAlpha(game.clone(), { maxDepth: 2, beam: 16, weights: SIGN_WEIGHTS, table: true });
    expect(result.value).toBeGreaterThan(shallow.value + 100);
  });

  it("places a lone tile on a pattern line", () => {
    const game = Game.create(5);
    game.returnOffersToBag();
    game.factories.fill(0);
    game.center.fill(0);
    game.factories[0] = 1;
    game.markerInCenter = false;
    const result = chooseAlpha(game, { maxDepth: 2, beam: 20, weights: SIGN_WEIGHTS });
    const dest = result.bestId % 6;
    expect(dest).not.toBe(5);
  });

  it("agrees with and without the transposition table", () => {
    const game = Game.create(6);
    const on = chooseAlpha(game, { maxDepth: 2, beam: 180, table: true });
    const off = chooseAlpha(game, { maxDepth: 2, beam: 180, table: false });
    expect(on.bestId).toBe(off.bestId);
    expect(on.value).toBe(off.value);
  });

  it("drops a last-round line that the remaining tiles cannot finish", () => {
    const early = Game.create(8);
    early.returnOffersToBag();
    early.factories.fill(0);
    early.center.fill(0);
    early.bag.fill(0);
    early.lid.fill(0);
    early.lineCount[4] = 1;
    early.lineColor[4] = 0;
    early.bag[0] = 10;
    early.round = 2;
    const late = early.clone();
    late.round = 5;
    late.bag[0] = 0;
    expect(evaluate(late, 0)).toBeLessThan(evaluate(early, 0));
  });

  it("values a finished first row above a finished last row", () => {
    const top = Game.create(9);
    top.returnOffersToBag();
    top.factories.fill(0);
    top.center.fill(0);
    top.markerInCenter = false;
    top.nextStarter = 1;
    const bottom = top.clone();
    for (let col = 0; col < 5; col += 1) top.wall[col] = 1;
    for (let col = 0; col < 5; col += 1) bottom.wall[20 + col] = 1;
    expect(evaluate(top, 0)).toBeGreaterThan(evaluate(bottom, 0));
  });

  it("matches the trained Faïence net on the held-out check", () => {
    if (FAIENCE_HIDDEN === 0) return;
    const forward = faienceForward(FAIENCE_CHECK_OBS, FAIENCE_CHECK_LEGAL);
    expect(forward).not.toBeNull();
    if (!forward) return;
    expect(forward.value).toBeCloseTo(FAIENCE_CHECK_VALUE, 4);
    for (const id of FAIENCE_CHECK_LEGAL) {
      expect(forward.policy[id]).toBeCloseTo(FAIENCE_CHECK_POLICY[id] ?? 0, 4);
    }
  });

  it("beats the greedy player", () => {
    const seeds = [41, 42, 43, 44, 45, 46];
    const result = matchChooser(seeds, (game, alphaSeat) => {
      if (game.current === alphaSeat) return chooseAlpha(game, { maxDepth: 3, beam: 12 }).bestId;
      return chooseHeuristic(game, new Rng(seeds[0] + game.round * 17 + game.current));
    });
    expect(result.wins).toBeGreaterThan(result.losses);
  });
});
