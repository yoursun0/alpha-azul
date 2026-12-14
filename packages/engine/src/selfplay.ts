import { ALPHA_WEIGHTS, type EvalWeights } from "./eval";
import { Game, type PlayerId } from "./game";
import { chooseAlpha, type AlphaOptions } from "./negamax";

export interface SeatResult {
  wins: number;
  losses: number;
  draws: number;
  /** This seat's points minus the other seat's points, summed over the games. */
  margin: number;
}

export function playGame(seed: number, choose: (game: Game) => number): Game {
  const game = Game.create(seed);
  let guard = 0;
  while (!game.over && guard < 500) {
    if (game.legalActionIds().length === 0) {
      game.forceEnd();
      break;
    }
    game.apply(choose(game));
    guard += 1;
  }
  if (!game.over) game.forceEnd();
  return game;
}

/** `left` and `right` alternate the opening seat. Result is from `left`. */
export function matchWeights(
  left: EvalWeights,
  right: EvalWeights,
  seeds: readonly number[],
  options: AlphaOptions,
): SeatResult {
  return playSeats(seeds, (game, leftSeat) => {
    const weights = game.current === leftSeat ? left : right;
    return chooseAlpha(game, { ...options, weights }).bestId;
  });
}

export function matchChooser(
  seeds: readonly number[],
  choose: (game: Game, alphaSeat: PlayerId) => number,
): SeatResult {
  return playSeats(seeds, choose);
}

function playSeats(
  seeds: readonly number[],
  choose: (game: Game, leftSeat: PlayerId) => number,
): SeatResult {
  const result: SeatResult = { wins: 0, losses: 0, draws: 0, margin: 0 };
  for (let i = 0; i < seeds.length; i += 1) {
    const leftSeat: PlayerId = i % 2 === 0 ? 0 : 1;
    const game = playGame(seeds[i], (current) => choose(current, leftSeat));
    const rightSeat: PlayerId = leftSeat === 0 ? 1 : 0;
    result.margin += game.scores[leftSeat] - game.scores[rightSeat];
    if (game.winner === leftSeat) result.wins += 1;
    else if (game.winner === rightSeat) result.losses += 1;
    else result.draws += 1;
  }
  return result;
}

export function cloneWeights(weights: EvalWeights = ALPHA_WEIGHTS): EvalWeights {
  return { ...weights };
}
