import {
  COLOR_COUNT,
  type ColorIndex,
  FACTORY_COUNT,
  type Game,
  WALL_SIZE,
  decodeAction,
  floorPenalty,
  wallColumn,
} from "./game";
import type { Rng } from "./rng";

/**
 * One-ply draft score: fill lines, finish a row when it is close,
 * and stay off the floor. Ties are broken by the caller’s rng.
 */
export function chooseHeuristic(game: Game, rng: Rng): number {
  const ids = game.legalActionIds();
  if (ids.length === 0) throw new Error("no legal moves");
  let best = -Infinity;
  const tied: number[] = [];
  for (const id of ids) {
    const score = scoreAction(game, id);
    if (score > best + 1e-6) {
      best = score;
      tied.length = 0;
      tied.push(id);
    } else if (Math.abs(score - best) <= 1e-6) {
      tied.push(id);
    }
  }
  return tied[rng.int(tied.length)];
}

export function chooseRandom(game: Game, rng: Rng): number {
  const ids = game.legalActionIds();
  if (ids.length === 0) throw new Error("no legal moves");
  return ids[rng.int(ids.length)];
}

function scoreAction(game: Game, id: number): number {
  const action = decodeAction(id);
  const player = game.current;
  const taken = game.sourceCount(action.source, action.color);
  let score = 0;

  if (action.source === FACTORY_COUNT && game.markerInCenter) {
    score -= 2;
  }

  if (action.dest === 5) {
    const occupants = game.floor[player].length + (action.source === FACTORY_COUNT && game.markerInCenter ? 1 : 0);
    score -= floorPenalty(occupants + taken) - floorPenalty(occupants);
    score -= taken * 0.5;
    return score;
  }

  const row = action.dest;
  const have = game.lineCount[player * WALL_SIZE + row];
  const space = row + 1 - have;
  const place = Math.min(space, taken);
  const overflow = taken - place;
  score += place * 2;
  score += ((have + place) / (row + 1)) * 1.5;

  if (have + place === row + 1) {
    score += 6;
    score += estimatePlacement(game, row, action.color);
    if (game.round >= 4) score += finishBonus(game, row, action.color);
  }

  if (overflow > 0) {
    const marker = action.source === FACTORY_COUNT && game.markerInCenter ? 1 : 0;
    const occupants = game.floor[player].length + marker;
    score -= (floorPenalty(occupants + overflow) - floorPenalty(occupants)) * 2;
  }

  return score;
}

function estimatePlacement(game: Game, row: number, color: ColorIndex): number {
  const player = game.current;
  const col = wallColumn(row, color);
  const wall = game.wall;
  const base = player * 25;
  const filled = (r: number, c: number) => r === row && c === col || wall[base + r * 5 + c] === 1;
  let horizontal = 1;
  for (let c = col - 1; c >= 0 && filled(row, c); c -= 1) horizontal += 1;
  for (let c = col + 1; c < WALL_SIZE && filled(row, c); c += 1) horizontal += 1;
  let vertical = 1;
  for (let r = row - 1; r >= 0 && filled(r, col); r -= 1) vertical += 1;
  for (let r = row + 1; r < WALL_SIZE && filled(r, col); r += 1) vertical += 1;
  if (horizontal === 1 && vertical === 1) return 1;
  let points = 0;
  if (horizontal > 1) points += horizontal;
  if (vertical > 1) points += vertical;
  return points;
}

function finishBonus(game: Game, row: number, color: ColorIndex): number {
  const player = game.current;
  const col = wallColumn(row, color);
  let rowCount = 0;
  let colCount = 0;
  for (let c = 0; c < WALL_SIZE; c += 1) {
    if (c !== col && game.wall[player * 25 + row * 5 + c] === 1) rowCount += 1;
  }
  for (let r = 0; r < WALL_SIZE; r += 1) {
    if (r !== row && game.wall[player * 25 + r * 5 + col] === 1) colCount += 1;
  }
  let bonus = 0;
  if (rowCount === WALL_SIZE - 1) bonus += 8;
  if (colCount === WALL_SIZE - 1) bonus += 6;
  let colorCount = 0;
  for (let r = 0; r < WALL_SIZE; r += 1) {
    const at = wallColumn(r, color);
    if (game.wall[player * 25 + r * 5 + at] === 1) colorCount += 1;
  }
  if (colorCount === COLOR_COUNT - 1) bonus += 5;
  return bonus;
}
