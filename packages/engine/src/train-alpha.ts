import { chooseHeuristic } from "./heuristic";
import { Game } from "./game";
import { Rng } from "./rng";
import { search } from "./search";
import { ALPHA_WEIGHTS, type EvalWeights } from "./eval";
import { chooseAlpha } from "./negamax";
import { cloneWeights, matchChooser, matchWeights, type SeatResult } from "./selfplay";

const TUNE_KEYS = ["progress", "row", "col", "color", "initiative", "denial", "floorExtra", "race"] as const;

const FACTORS = [0.6, 0.8, 1.25, 1.6];
const TRAIN_SEEDS = [11, 12, 13, 14];
const TRAIN_OPTIONS = { maxDepth: 3, beam: 10, table: true };

function format(result: SeatResult): string {
  return `${result.wins}-${result.losses}-${result.draws} margin ${result.margin}`;
}

function better(next: SeatResult, prev: SeatResult): boolean {
  if (next.wins !== prev.wins) return next.wins > prev.wins;
  if (next.losses !== prev.losses) return next.losses < prev.losses;
  return next.margin > prev.margin;
}

function accept(result: SeatResult): boolean {
  if (result.wins !== result.losses) return result.wins > result.losses;
  return result.margin > 0;
}

function bench(): void {
  const game = Game.create(1);
  for (const depth of [2, 3, 4, 5, 6]) {
    const started = performance.now();
    const result = chooseAlpha(game, { maxDepth: depth, beam: 12 });
    console.log(
      `bench depth ${depth} beam 12: ${(performance.now() - started).toFixed(0)} ms, nodes ${result.nodes}, value ${result.value}, reached ${result.depth}`,
    );
  }
}

function againstGreedy(weights: EvalWeights, seeds: readonly number[], maxDepth: number, beam: number): SeatResult {
  return matchChooser(seeds, (game, alphaSeat) => {
    if (game.current === alphaSeat) return chooseAlpha(game, { maxDepth, beam, weights }).bestId;
    return chooseHeuristic(game, new Rng(9000 + game.rng + game.round));
  });
}

function againstSearch(weights: EvalWeights, seeds: readonly number[], sims: number, maxDepth: number, beam: number): SeatResult {
  return matchChooser(seeds, (game, alphaSeat) => {
    if (game.current === alphaSeat) return chooseAlpha(game, { maxDepth, beam, weights }).bestId;
    return search(game, { sims, seed: game.rng + game.round * 100 + game.current }).bestId;
  });
}

function tune(): EvalWeights {
  let current = cloneWeights();
  for (let pass = 0; pass < 2; pass += 1) {
    for (const key of TUNE_KEYS) {
      let best = current;
      let bestResult: SeatResult = { wins: 0, losses: 0, draws: 0, margin: 0 };
      for (const factor of FACTORS) {
        const trial = cloneWeights(current);
        trial[key] = Math.max(0, Math.round(current[key] * factor));
        if (trial[key] === current[key]) continue;
        const result = matchWeights(trial, current, TRAIN_SEEDS, TRAIN_OPTIONS);
        console.log(`pass ${pass + 1} ${key} ${current[key]} -> ${trial[key]}: ${format(result)}`);
        if (accept(result) && better(result, bestResult)) {
          best = trial;
          bestResult = result;
        }
      }
      if (best !== current) {
        console.log(`keep ${key} = ${best[key]} (${format(bestResult)})`);
        current = best;
      }
    }
  }
  return current;
}

function probe(): void {
  const seeds = Array.from({ length: 12 }, (_, i) => 41 + i);
  const greedy = againstGreedy(ALPHA_WEIGHTS, seeds, 4, 12);
  console.log(`12 games vs greedy depth 4 beam 12: ${format(greedy)}`);
  const searched = againstSearch(ALPHA_WEIGHTS, seeds.slice(0, 8), 64, 4, 12);
  console.log(`8 games vs search 64: ${format(searched)}`);
}

function deepTune(): void {
  const seeds = [101, 102, 103, 104, 105, 106];
  const options = { maxDepth: 4, beam: 12, table: true };
  let current = cloneWeights();
  for (const key of TUNE_KEYS) {
    let best = current;
    let bestResult: SeatResult = { wins: 0, losses: 0, draws: 0, margin: -1 };
    for (const factor of [0.75, 1.35]) {
      const trial = cloneWeights(current);
      trial[key] = Math.max(0, Math.round(current[key] * factor));
      if (trial[key] === current[key]) continue;
      const result = matchWeights(trial, current, seeds, options);
      console.log(`deep ${key} ${current[key]} -> ${trial[key]}: ${format(result)}`);
      const strong = result.wins >= 4 && result.wins > result.losses && result.margin > 0;
      if (strong && better(result, bestResult)) {
        best = trial;
        bestResult = result;
      }
    }
    if (best !== current) {
      console.log(`deep keep ${key} = ${best[key]} (${format(bestResult)})`);
      current = best;
    }
  }
  const check = matchWeights(current, ALPHA_WEIGHTS, [201, 202, 203, 204, 205, 206, 207, 208], options);
  console.log(`deep tuned vs hand: ${format(check)}`);
  console.log(`DEEP_WEIGHTS ${JSON.stringify(current)}`);
}

function gate(): void {
  const greedy = againstGreedy(ALPHA_WEIGHTS, [41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52], 4, 12);
  console.log(`gate vs greedy depth 4: ${format(greedy)}`);
  const searched = againstSearch(ALPHA_WEIGHTS, [61, 62, 63, 64, 65, 66, 67, 68], 64, 4, 12);
  console.log(`gate vs search 64: ${format(searched)}`);
  const deepSearch = againstSearch(ALPHA_WEIGHTS, [71, 72, 73, 74, 75, 76], 200, 4, 12);
  console.log(`gate vs search 200: ${format(deepSearch)}`);
}

function main(): void {
  if (process.argv.includes("--deep")) {
    deepTune();
    return;
  }
  if (process.argv.includes("--gate")) {
    gate();
    return;
  }
  bench();
  if (process.argv.includes("--bench")) return;
  if (process.argv.includes("--probe")) {
    probe();
    return;
  }

  const baseline = againstGreedy(ALPHA_WEIGHTS, [21, 22, 23, 24], 4, 12);
  console.log(`baseline vs greedy depth 4: ${format(baseline)}`);

  const tuned = tune();
  console.log(`tuned weights ${JSON.stringify(tuned)}`);

  const deeper = matchWeights(tuned, ALPHA_WEIGHTS, [31, 32, 33, 34, 35, 36], { maxDepth: 4, beam: 12 });
  console.log(`tuned vs hand weights at depth 4: ${format(deeper)}`);
  const keep = accept(deeper) || (deeper.wins === deeper.losses && deeper.margin >= 0) ? tuned : cloneWeights();
  if (keep === tuned) console.log("keeping tuned weights");
  else console.log("reverting to hand weights; deeper search did not prefer the tune");

  const greedy = againstGreedy(keep, [41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52], 4, 12);
  console.log(`final vs greedy depth 4: ${format(greedy)}`);
  const searched = againstSearch(keep, [61, 62, 63, 64, 65, 66, 67, 68], 64, 4, 12);
  console.log(`final vs search 64: ${format(searched)}`);
  const deepSearch = againstSearch(keep, [71, 72, 73, 74, 75, 76], 200, 4, 12);
  console.log(`final vs search 200: ${format(deepSearch)}`);
  console.log(`ALPHA_WEIGHTS ${JSON.stringify(keep)}`);
}

main();
