import {
  COLOR_COUNT,
  FLOOR_PENALTY,
  WALL_SIZE,
  placementDetail,
  wallColumn,
  type ColorIndex,
  type Game,
  type PlayerId,
} from "./game";

export interface ScoreCell {
  row: number;
  col: number;
}

export interface PlaceBeat {
  kind: "place";
  player: PlayerId;
  row: number;
  col: number;
  color: ColorIndex;
  points: number;
  scoreAfter: number;
  rowRun: number;
  columnRun: number;
  cells: ScoreCell[];
}

export interface FloorBeat {
  kind: "floor";
  player: PlayerId;
  index: number;
  points: number;
  scoreAfter: number;
}

export interface BonusBeat {
  kind: "bonus";
  player: PlayerId;
  bonus: "row" | "column" | "color";
  index: number;
  points: number;
  scoreAfter: number;
  cells: ScoreCell[];
}

export type ScoreBeat = PlaceBeat | FloorBeat | BonusBeat;

/**
 * The wall-phase steps for a game whose offers are already empty.
 * Final `scoreAfter` values match `resolveRound` before the next deal.
 */
export function planRoundScore(game: Game): ScoreBeat[] {
  const wall = new Uint8Array(game.wall);
  const scores: [number, number] = [game.scores[0], game.scores[1]];
  const beats: ScoreBeat[] = [];

  for (const player of [0, 1] as const) {
    for (let row = 0; row < WALL_SIZE; row += 1) {
      const index = player * WALL_SIZE + row;
      const capacity = row + 1;
      if (game.lineCount[index] !== capacity || game.lineColor[index] === -1) continue;
      const color = game.lineColor[index] as ColorIndex;
      const col = wallColumn(row, color);
      wall[player * 25 + row * 5 + col] = 1;
      const detail = placementDetail(wall, player, row, col);
      scores[player] += detail.points;
      beats.push({
        kind: "place",
        player,
        row,
        col,
        color,
        points: detail.points,
        scoreAfter: scores[player],
        rowRun: detail.horizontal.length,
        columnRun: detail.vertical.length,
        cells: runCells(row, col, detail.horizontal, detail.vertical),
      });
    }
    for (let index = 0; index < game.floor[player].length; index += 1) {
      const loss = FLOOR_PENALTY[index];
      scores[player] = Math.max(0, scores[player] - loss);
      beats.push({
        kind: "floor",
        player,
        index,
        points: loss,
        scoreAfter: scores[player],
      });
    }
  }

  if (!anyCompleteRow(wall)) return beats;

  for (const player of [0, 1] as const) {
    for (let row = 0; row < WALL_SIZE; row += 1) {
      if (!rowComplete(wall, player, row)) continue;
      scores[player] += 2;
      const cells = Array.from({ length: WALL_SIZE }, (_, col) => ({ row, col }));
      beats.push({
        kind: "bonus",
        player,
        bonus: "row",
        index: row,
        points: 2,
        scoreAfter: scores[player],
        cells,
      });
    }
    for (let col = 0; col < WALL_SIZE; col += 1) {
      if (!columnComplete(wall, player, col)) continue;
      scores[player] += 7;
      const cells = Array.from({ length: WALL_SIZE }, (_, row) => ({ row, col }));
      beats.push({
        kind: "bonus",
        player,
        bonus: "column",
        index: col,
        points: 7,
        scoreAfter: scores[player],
        cells,
      });
    }
    for (let color = 0; color < COLOR_COUNT; color += 1) {
      if (!colorComplete(wall, player, color as ColorIndex)) continue;
      scores[player] += 10;
      const cells = Array.from({ length: WALL_SIZE }, (_, row) => ({
        row,
        col: wallColumn(row, color as ColorIndex),
      }));
      beats.push({
        kind: "bonus",
        player,
        bonus: "color",
        index: color,
        points: 10,
        scoreAfter: scores[player],
        cells,
      });
    }
  }

  return beats;
}

function runCells(
  row: number,
  col: number,
  horizontal: number[],
  vertical: number[],
): ScoreCell[] {
  const cells: ScoreCell[] = [{ row, col }];
  if (horizontal.length > 1) {
    for (const runCol of horizontal) {
      if (runCol !== col) cells.push({ row, col: runCol });
    }
  }
  if (vertical.length > 1) {
    for (const runRow of vertical) {
      if (runRow !== row) cells.push({ row: runRow, col });
    }
  }
  return cells;
}

function anyCompleteRow(wall: Uint8Array): boolean {
  for (const player of [0, 1] as const) {
    for (let row = 0; row < WALL_SIZE; row += 1) {
      if (rowComplete(wall, player, row)) return true;
    }
  }
  return false;
}

function rowComplete(wall: Uint8Array, player: PlayerId, row: number): boolean {
  const base = player * 25 + row * 5;
  for (let col = 0; col < WALL_SIZE; col += 1) {
    if (wall[base + col] === 0) return false;
  }
  return true;
}

function columnComplete(wall: Uint8Array, player: PlayerId, col: number): boolean {
  for (let row = 0; row < WALL_SIZE; row += 1) {
    if (wall[player * 25 + row * 5 + col] === 0) return false;
  }
  return true;
}

function colorComplete(wall: Uint8Array, player: PlayerId, color: ColorIndex): boolean {
  for (let row = 0; row < WALL_SIZE; row += 1) {
    const col = wallColumn(row, color);
    if (wall[player * 25 + row * 5 + col] === 0) return false;
  }
  return true;
}
