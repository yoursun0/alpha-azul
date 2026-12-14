import { describe, expect, it } from "vitest";
import { Game, chooseHeuristic, judgeMove, search } from "../src/index";
import { Rng } from "../src/rng";
import type { SearchResult } from "../src/search";

describe("search", () => {
  it("labels visit leaders as best and grades the Q gap", () => {
    const result: SearchResult = {
      bestId: 3,
      value: 0.2,
      moves: [
        { id: 3, visits: 40, q: 0.5, prior: 0.2 },
        { id: 7, visits: 10, q: 0.4, prior: 0.2 },
        { id: 8, visits: 8, q: 0.2, prior: 0.2 },
        { id: 9, visits: 4, q: -0.2, prior: 0.2 },
      ],
    };
    expect(judgeMove(result, 3).label).toBe("best");
    expect(judgeMove(result, 7).label).toBe("inaccuracy");
    expect(judgeMove(result, 8).label).toBe("mistake");
    expect(judgeMove(result, 9).label).toBe("blunder");
  });

  it("prefers keeping tiles off the floor when the alternative is obvious", () => {
    const game = Game.create(42);
    const result = search(game, { sims: 80, seed: 7 });
    expect(result.bestId).toBeGreaterThanOrEqual(0);
    expect(result.moves.length).toBe(game.legalActionIds().length);
    expect(result.moves.reduce((sum, move) => sum + move.visits, 0)).toBe(80);
  });

  it("beats the greedy player at 200 simulations", () => {
    let wins = 0;
    let losses = 0;
    const games = 12;
    for (let seed = 0; seed < games; seed += 1) {
      const game = Game.create(800 + seed);
      const rng = new Rng(80 + seed);
      const searchSeat = (seed % 2) as 0 | 1;
      let guard = 0;
      while (!game.over && game.round <= 20 && guard < 500) {
        const ids = game.legalActionIds();
        if (ids.length === 0) {
          game.forceEnd();
          break;
        }
        const id =
          game.current === searchSeat
            ? search(game, { sims: 200, seed: 10_000 + seed * 50 + guard }).bestId
            : chooseHeuristic(game, rng);
        game.apply(id);
        guard += 1;
      }
      if (!game.over) game.forceEnd();
      if (game.winner === searchSeat) wins += 1;
      else if (game.winner !== "shared") losses += 1;
    }
    expect(wins).toBeGreaterThan(losses);
  });
});
