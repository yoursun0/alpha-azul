import {
  COLOR_COUNT,
  type ColorIndex,
  FACTORY_COUNT,
  type Game,
  type PlayerId,
  WALL_SIZE,
  floorPenalty,
  otherPlayer,
  placementPoints,
  wallColumn,
} from "./game";

/**
 * Alpha Azul v1.1 static evaluation.
 * Centipoints for `seat`: 100 is one point already on the score track.
 * Round-end projection places full pattern lines in the same row order as `Game.resolveRound`.
 * The plan terms follow a strong 2-player habit: fill pattern rows 1 and 2, build one
 * middle column, and treat a line that cannot be finished as worth nothing.
 */
export interface EvalWeights {
  /** Centipoints per projected score point. */
  score: number;
  /** Centipoints scaled by how full a partial pattern line is. */
  progress: number;
  /** Centipoints per filled-square squared on an unfinished row. */
  row: number;
  /** Centipoints per filled-square squared on an unfinished column. */
  col: number;
  /** Centipoints per filled-square squared on an unfinished color. */
  color: number;
  /** Centipoints for holding the first-player token. */
  initiative: number;
  /** Centipoints per expected point of a one-short line whose color is still offered. */
  denial: number;
  /** Extra centipoints per floor-penalty point, on top of the real penalty in `score`. */
  floorExtra: number;
  /** Centipoints per row that is one tile from ending the game. */
  race: number;
  /** Centipoints for being the seat about to draft, at a leaf the search does not expand. */
  tempo: number;
  /** Scales the plan for pattern rows 1 and 2, and an edge-column start on row 4 or 5 while those are empty. */
  top: number;
  /** Extra centipoints per filled-square squared on a middle column (2, 3, or 4). */
  middle: number;
  /** Centipoints for one advanced column rather than several partial columns. */
  focus: number;
}

/**
 * Hand weights for v1.1. Rows 1–2 and a single middle column are the plan.
 * A full color is a rare extra, so `color` is lower than in v1.0.
 * The first-player weight is scaled up when a color is scarce and zeroed in the last round.
 */
export const ALPHA_WEIGHTS: EvalWeights = {
  score: 100,
  progress: 30,
  row: 18,
  col: 28,
  color: 18,
  initiative: 70,
  denial: 68,
  floorExtra: 23,
  race: 188,
  tempo: 60,
  top: 6,
  middle: 10,
  focus: 10,
};

const PLAYERS: readonly PlayerId[] = [0, 1];

export function evaluate(game: Game, seat: PlayerId, weights: EvalWeights = ALPHA_WEIGHTS): number {
  const opp = otherPlayer(seat);
  if (game.over) return (game.scores[seat] - game.scores[opp]) * weights.score;

  const projected = project(game);
  const late =
    projected.ended ||
    game.round >= 5 ||
    closeRows(projected.wall, 0) + closeRows(projected.wall, 1) > 0;
  let value = (projected.scores[seat] - projected.scores[opp]) * weights.score;
  value +=
    patternPotential(game, projected.wall, seat, weights, projected.ended, late) -
    patternPotential(game, projected.wall, opp, weights, projected.ended, late);
  value += (exposed(game, projected.wall, seat) - exposed(game, projected.wall, opp)) * weights.denial;

  const ours = shape(projected.wall, seat);
  const theirs = shape(projected.wall, opp);
  value += (ours.row - theirs.row) * weights.row;
  value += (ours.col - theirs.col) * weights.col;
  value += (ours.color - theirs.color) * weights.color;
  value += (floorPenalty(game.floor[opp].length) - floorPenalty(game.floor[seat].length)) * weights.floorExtra;
  value += (topPlan(game, projected.wall, seat) - topPlan(game, projected.wall, opp)) * weights.top;
  value += (middleShape(projected.wall, seat) - middleShape(projected.wall, opp)) * weights.middle;
  value += (columnFocus(projected.wall, seat) - columnFocus(projected.wall, opp)) * weights.focus;

  if (!game.markerInCenter) {
    const scale = initiativeScale(game, late);
    value += (game.nextStarter === seat ? scale : -scale) * weights.initiative;
  }
  if (!projected.ended && (closeRows(projected.wall, 0) > 0 || closeRows(projected.wall, 1) > 0)) {
    value += (closeRows(projected.wall, seat) - closeRows(projected.wall, opp)) * weights.race;
    value += (endBonus(projected.wall, seat) - endBonus(projected.wall, opp)) * weights.score;
  }
  value += game.current === seat ? weights.tempo : -weights.tempo;
  return value;
}

/** What the score track will read after full pattern lines tile and the spill is paid. */
export function projectedScores(game: Game): [number, number] {
  if (game.over) return [game.scores[0], game.scores[1]];
  return project(game).scores;
}

/** Points a tile would score at (row, col) if that cell is still empty. */
export function neighborPoints(wall: Uint8Array, player: number, row: number, col: number): number {
  const filled = (r: number, c: number) => wall[player * 25 + r * 5 + c] === 1;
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

interface Projection {
  scores: [number, number];
  wall: Uint8Array;
  ended: boolean;
}

function project(game: Game): Projection {
  const wall = new Uint8Array(game.wall);
  const scores: [number, number] = [game.scores[0], game.scores[1]];
  for (const player of PLAYERS) {
    for (let row = 0; row < WALL_SIZE; row += 1) {
      const index = player * WALL_SIZE + row;
      const capacity = row + 1;
      if (game.lineCount[index] !== capacity || game.lineColor[index] < 0) continue;
      const color = game.lineColor[index] as ColorIndex;
      const col = wallColumn(row, color);
      const cell = player * 25 + row * 5 + col;
      wall[cell] = 1;
      scores[player] += placementPoints(wall, player, row, col);
    }
    scores[player] = Math.max(0, scores[player] - floorPenalty(game.floor[player].length));
  }
  const ended = anyCompleteRow(wall);
  if (ended) {
    scores[0] += endBonus(wall, 0);
    scores[1] += endBonus(wall, 1);
  }
  return { scores, wall, ended };
}

/** Tiles of `color` still drawable. In a late round only the tiles on the table count. */
export function colorSupply(game: Game, color: ColorIndex, late: boolean): number {
  let count = offered(game, color);
  if (!late) count += game.bag[color] + game.lid[color];
  return count;
}

function patternPotential(
  game: Game,
  wall: Uint8Array,
  player: PlayerId,
  weights: EvalWeights,
  ended: boolean,
  late: boolean,
): number {
  if (ended || weights.progress === 0) return 0;
  let total = 0;
  for (let row = 0; row < WALL_SIZE; row += 1) {
    const index = player * WALL_SIZE + row;
    const count = game.lineCount[index];
    const capacity = row + 1;
    const color = game.lineColor[index];
    if (count <= 0 || count >= capacity || color < 0) continue;
    const need = capacity - count;
    if (colorSupply(game, color as ColorIndex, late) < need) continue;
    const pts = neighborPoints(wall, player, row, wallColumn(row, color as ColorIndex));
    total += Math.floor((count * pts * weights.progress) / capacity);
  }
  return total;
}

function topPlan(game: Game, wall: Uint8Array, player: PlayerId): number {
  let value = 0;
  for (let row = 0; row < 2; row += 1) {
    const onWall = countRow(wall, player, row);
    const index = player * WALL_SIZE + row;
    const count = game.lineCount[index];
    if (onWall === WALL_SIZE || count === row + 1) value += 12;
    else value += onWall * 2 + count * 3;
  }
  const topIdle =
    countRow(wall, player, 0) < WALL_SIZE &&
    game.lineCount[player * WALL_SIZE] === 0 &&
    countRow(wall, player, 1) < WALL_SIZE &&
    game.lineCount[player * WALL_SIZE + 1] === 0;
  if (!topIdle) return value;
  for (const row of [3, 4]) {
    const index = player * WALL_SIZE + row;
    const count = game.lineCount[index];
    const color = game.lineColor[index];
    if (count <= 0 || color < 0) continue;
    const col = wallColumn(row, color as ColorIndex);
    if (col === 0 || col === 4) value -= count * (row === 4 ? 6 : 4);
    else value += count;
  }
  return value;
}

function middleShape(wall: Uint8Array, player: number): number {
  let total = 0;
  for (const col of [1, 2, 3]) {
    const filled = countCol(wall, player, col);
    if (filled < WALL_SIZE) total += filled * filled;
  }
  return total;
}

function columnFocus(wall: Uint8Array, player: number): number {
  let best = 0;
  let sum = 0;
  for (let col = 0; col < WALL_SIZE; col += 1) {
    const squared = countCol(wall, player, col) ** 2;
    sum += squared;
    if (squared > best) best = squared;
  }
  return best * 3 - (sum - best);
}

function initiativeScale(game: Game, late: boolean): number {
  if (late) return 0;
  let pressure = 0;
  for (const player of PLAYERS) {
    for (let row = 0; row < WALL_SIZE; row += 1) {
      const index = player * WALL_SIZE + row;
      const count = game.lineCount[index];
      const color = game.lineColor[index];
      const capacity = row + 1;
      if (count <= 0 || color < 0 || count >= capacity) continue;
      const need = capacity - count;
      const future = game.bag[color] + game.lid[color];
      const supply = future + offered(game, color as ColorIndex);
      if (supply < need) pressure += 3;
      else if (future <= need) pressure += 2;
      else if (future <= need + 1) pressure += 1;
    }
  }
  if (pressure <= 0) return 1;
  return Math.min(4, 1 + Math.floor(pressure / 2));
}

function exposed(game: Game, wall: Uint8Array, player: PlayerId): number {
  let total = 0;
  for (let row = 1; row < WALL_SIZE; row += 1) {
    const index = player * WALL_SIZE + row;
    if (game.lineCount[index] !== row || game.lineColor[index] < 0) continue;
    const color = game.lineColor[index] as ColorIndex;
    if (offered(game, color) === 0) continue;
    total += neighborPoints(wall, player, row, wallColumn(row, color));
  }
  return total;
}

function offered(game: Game, color: ColorIndex): number {
  let count = game.center[color];
  for (let factory = 0; factory < FACTORY_COUNT; factory += 1) {
    count += game.factories[factory * COLOR_COUNT + color];
  }
  return count;
}

function shape(wall: Uint8Array, player: number): { row: number; col: number; color: number } {
  let row = 0;
  let col = 0;
  let color = 0;
  for (let line = 0; line < WALL_SIZE; line += 1) {
    const rows = countRow(wall, player, line);
    const cols = countCol(wall, player, line);
    const colors = countColor(wall, player, line as ColorIndex);
    if (rows < WALL_SIZE) row += rows * rows;
    if (cols < WALL_SIZE) col += cols * cols;
    if (colors < WALL_SIZE) color += colors * colors;
  }
  return { row, col, color };
}

function closeRows(wall: Uint8Array, player: number): number {
  let close = 0;
  for (let row = 0; row < WALL_SIZE; row += 1) {
    if (countRow(wall, player, row) === 4) close += 1;
  }
  return close;
}

function anyCompleteRow(wall: Uint8Array): boolean {
  for (const player of PLAYERS) {
    for (let row = 0; row < WALL_SIZE; row += 1) {
      if (countRow(wall, player, row) === WALL_SIZE) return true;
    }
  }
  return false;
}

function endBonus(wall: Uint8Array, player: number): number {
  let rows = 0;
  let cols = 0;
  let colors = 0;
  for (let line = 0; line < WALL_SIZE; line += 1) {
    if (countRow(wall, player, line) === WALL_SIZE) rows += 1;
    if (countCol(wall, player, line) === WALL_SIZE) cols += 1;
    if (countColor(wall, player, line as ColorIndex) === WALL_SIZE) colors += 1;
  }
  return rows * 2 + cols * 7 + colors * 10;
}

function countRow(wall: Uint8Array, player: number, row: number): number {
  const base = player * 25 + row * 5;
  let count = 0;
  for (let col = 0; col < WALL_SIZE; col += 1) if (wall[base + col] === 1) count += 1;
  return count;
}

function countCol(wall: Uint8Array, player: number, col: number): number {
  let count = 0;
  for (let row = 0; row < WALL_SIZE; row += 1) {
    if (wall[player * 25 + row * 5 + col] === 1) count += 1;
  }
  return count;
}

function countColor(wall: Uint8Array, player: number, color: ColorIndex): number {
  let count = 0;
  for (let row = 0; row < WALL_SIZE; row += 1) {
    if (wall[player * 25 + row * 5 + wallColumn(row, color)] === 1) count += 1;
  }
  return count;
}
