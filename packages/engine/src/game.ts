import { mulberryNext } from "./rng";

export const COLOR_COUNT = 5;
export const TILES_PER_COLOR = 20;
export const PLAYER_COUNT = 2;
export const FACTORY_COUNT = 5;
export const TILES_PER_FACTORY = 4;
export const WALL_SIZE = 5;
export const FLOOR_LIMIT = 7;
export const FLOOR_PENALTY = [1, 1, 2, 2, 2, 3, 3] as const;
/** (5 factories + center) × 5 colors × (5 lines + floor). */
export const ACTION_SPACE = 180;
/** Rollouts stop after this round and score the board. Real games end sooner. */
export const ROLLOUT_ROUND_CAP = 20;

export type ColorIndex = 0 | 1 | 2 | 3 | 4;
export type PlayerId = 0 | 1;
export type Winner = PlayerId | "shared";

export type FloorSlot =
  | { kind: "tile"; color: ColorIndex }
  | { kind: "marker" };

export interface Action {
  source: number;
  color: ColorIndex;
  dest: number;
}

export function otherPlayer(player: PlayerId): PlayerId {
  return player === 0 ? 1 : 0;
}

export function wallColumn(row: number, color: ColorIndex): number {
  return (color + row) % WALL_SIZE;
}

export function wallColor(row: number, col: number): ColorIndex {
  return (((col - row) % WALL_SIZE) + WALL_SIZE) % WALL_SIZE as ColorIndex;
}

export function encodeAction(action: Action): number {
  return (action.source * COLOR_COUNT + action.color) * 6 + action.dest;
}

export function decodeAction(id: number): Action {
  const dest = id % 6;
  const rest = Math.floor(id / 6);
  const color = (rest % COLOR_COUNT) as ColorIndex;
  const source = Math.floor(rest / COLOR_COUNT);
  return { source, color, dest };
}

export function floorPenalty(occupants: number): number {
  let penalty = 0;
  const n = Math.min(occupants, FLOOR_LIMIT);
  for (let i = 0; i < n; i += 1) penalty += FLOOR_PENALTY[i];
  return penalty;
}

export interface PlacementDetail {
  points: number;
  /** Columns in this row that touch the new tile, including itself. */
  horizontal: number[];
  /** Rows in this column that touch the new tile, including itself. */
  vertical: number[];
}

/** Points for a tile that is already on `wall` at (row, col), plus the runs that earned them. */
export function placementDetail(
  wall: Uint8Array,
  player: PlayerId,
  row: number,
  col: number,
): PlacementDetail {
  const base = player * 25;
  const filled = (r: number, c: number) => wall[base + r * 5 + c] === 1;
  const horizontal = [col];
  for (let c = col - 1; c >= 0 && filled(row, c); c -= 1) horizontal.unshift(c);
  for (let c = col + 1; c < WALL_SIZE && filled(row, c); c += 1) horizontal.push(c);
  const vertical = [row];
  for (let r = row - 1; r >= 0 && filled(r, col); r -= 1) vertical.unshift(r);
  for (let r = row + 1; r < WALL_SIZE && filled(r, col); r += 1) vertical.push(r);
  if (horizontal.length === 1 && vertical.length === 1) {
    return { points: 1, horizontal, vertical };
  }
  let points = 0;
  if (horizontal.length > 1) points += horizontal.length;
  if (vertical.length > 1) points += vertical.length;
  return { points, horizontal, vertical };
}

/** Points for a tile that is already on `wall` at (row, col). */
export function placementPoints(
  wall: Uint8Array,
  player: PlayerId,
  row: number,
  col: number,
): number {
  return placementDetail(wall, player, row, col).points;
}

function sumCounts(counts: ArrayLike<number>): number {
  let total = 0;
  for (let i = 0; i < counts.length; i += 1) total += counts[i];
  return total;
}

/**
 * 2-player colored-wall game.
 * `apply` mutates. Clone first if you need the previous position.
 * Callers pass legal action ids.
 */
export class Game {
  /** factory * 5 + color */
  factories = new Int16Array(FACTORY_COUNT * COLOR_COUNT);
  center = new Int16Array(COLOR_COUNT);
  markerInCenter = true;
  /** -1 empty, else color. player * 5 + row */
  lineColor = new Int16Array(PLAYER_COUNT * WALL_SIZE).fill(-1);
  lineCount = new Int16Array(PLAYER_COUNT * WALL_SIZE);
  /** 1 if filled. player * 25 + row * 5 + col */
  wall = new Uint8Array(PLAYER_COUNT * WALL_SIZE * WALL_SIZE);
  floor: [FloorSlot[], FloorSlot[]] = [[], []];
  scores = new Int16Array(PLAYER_COUNT);
  bag = new Int16Array(COLOR_COUNT);
  lid = new Int16Array(COLOR_COUNT);
  current: PlayerId = 0;
  /** Who starts the next round if the marker is not taken again. */
  nextStarter: PlayerId = 0;
  round = 1;
  over = false;
  winner: Winner | null = null;
  rng = 1;

  static create(seed: number): Game {
    const game = new Game();
    game.rng = seed >>> 0;
    game.bag.fill(TILES_PER_COLOR);
    game.refillFactories();
    return game;
  }

  clone(): Game {
    const copy = new Game();
    copy.factories.set(this.factories);
    copy.center.set(this.center);
    copy.markerInCenter = this.markerInCenter;
    copy.lineColor.set(this.lineColor);
    copy.lineCount.set(this.lineCount);
    copy.wall.set(this.wall);
    copy.floor = [this.floor[0].slice(), this.floor[1].slice()];
    copy.scores.set(this.scores);
    copy.bag.set(this.bag);
    copy.lid.set(this.lid);
    copy.current = this.current;
    copy.nextStarter = this.nextStarter;
    copy.round = this.round;
    copy.over = this.over;
    copy.winner = this.winner;
    copy.rng = this.rng;
    return copy;
  }

  tileCount(): number {
    let tiles = sumCounts(this.factories) + sumCounts(this.center) + sumCounts(this.bag) + sumCounts(this.lid);
    tiles += sumCounts(this.lineCount);
    for (let i = 0; i < this.wall.length; i += 1) tiles += this.wall[i];
    for (const player of [0, 1] as const) {
      for (const slot of this.floor[player]) {
        if (slot.kind === "tile") tiles += 1;
      }
    }
    return tiles;
  }

  sourceCount(source: number, color: ColorIndex): number {
    if (source < FACTORY_COUNT) return this.factories[source * COLOR_COUNT + color];
    return this.center[color];
  }

  canPlace(player: PlayerId, row: number, color: ColorIndex): boolean {
    const index = player * WALL_SIZE + row;
    const existing = this.lineColor[index];
    if (this.lineCount[index] >= row + 1) return false;
    if (existing !== -1 && existing !== color) return false;
    const col = wallColumn(row, color);
    return this.wall[player * 25 + row * 5 + col] === 0;
  }

  legalActionIds(): number[] {
    if (this.over) return [];
    const ids: number[] = [];
    const player = this.current;
    for (let source = 0; source < FACTORY_COUNT + 1; source += 1) {
      for (let color = 0; color < COLOR_COUNT; color += 1) {
        const colorIndex = color as ColorIndex;
        if (this.sourceCount(source, colorIndex) === 0) continue;
        for (let row = 0; row < WALL_SIZE; row += 1) {
          if (this.canPlace(player, row, colorIndex)) {
            ids.push((source * COLOR_COUNT + color) * 6 + row);
          }
        }
        ids.push((source * COLOR_COUNT + color) * 6 + 5);
      }
    }
    return ids;
  }

  isLegal(id: number): boolean {
    return this.legalActionIds().includes(id);
  }

  /**
   * Take one draft. Returns true when the dishes and the center are empty
   * and the wall still has to be scored.
   */
  stageDraft(id: number): boolean {
    if (this.over) throw new Error("game is over");
    const action = decodeAction(id);
    const player = this.current;
    const taken = this.takeFromSource(action.source, action.color);
    if (taken <= 0) throw new Error(`illegal action ${id}`);

    if (action.source === FACTORY_COUNT && this.markerInCenter) {
      this.markerInCenter = false;
      this.nextStarter = player;
      this.placeOnFloor(player, { kind: "marker" });
    }

    this.giveTiles(player, action.dest, action.color, taken);
    if (this.offersEmpty()) return true;
    this.current = otherPlayer(player);
    return false;
  }

  /** Tile the wall, pay the spill, then deal the next round or end the game. */
  resolveRound(): void {
    this.wallPhase();
    if (this.hasCompleteRow()) {
      this.applyEndBonuses();
      this.over = true;
      this.winner = this.decideWinner();
      return;
    }
    this.prepareNextRound();
  }

  apply(id: number): void {
    if (this.stageDraft(id)) this.resolveRound();
  }

  /**
   * Score the position as a finished game without playing further.
   * Used when a random playout passes the round cap. Does not change a game
   * that has already ended.
   */
  forceEnd(): void {
    if (this.over) return;
    this.applyEndBonuses();
    this.over = true;
    this.winner = this.decideWinner();
  }

  /** Move factory and center tiles back into the bag. The marker stays put. */
  returnOffersToBag(): void {
    for (let i = 0; i < this.factories.length; i += 1) {
      const color = i % COLOR_COUNT;
      this.bag[color] += this.factories[i];
      this.factories[i] = 0;
    }
    for (let color = 0; color < COLOR_COUNT; color += 1) {
      this.bag[color] += this.center[color];
      this.center[color] = 0;
    }
  }

  setBagAndLid(bag: ArrayLike<number>, lid: ArrayLike<number>): void {
    for (let color = 0; color < COLOR_COUNT; color += 1) {
      this.bag[color] = bag[color];
      this.lid[color] = lid[color];
    }
  }

  refillFactories(): void {
    for (let factory = 0; factory < FACTORY_COUNT; factory += 1) {
      for (let slot = 0; slot < TILES_PER_FACTORY; slot += 1) {
        const color = this.drawTile();
        if (color === null) return;
        this.factories[factory * COLOR_COUNT + color] += 1;
      }
    }
  }

  completeRows(player: PlayerId): number {
    let rows = 0;
    for (let row = 0; row < WALL_SIZE; row += 1) {
      if (this.rowFilled(player, row)) rows += 1;
    }
    return rows;
  }

  private takeFromSource(source: number, color: ColorIndex): number {
    if (source < FACTORY_COUNT) {
      const index = source * COLOR_COUNT + color;
      const taken = this.factories[index];
      this.factories[index] = 0;
      for (let other = 0; other < COLOR_COUNT; other += 1) {
        const from = source * COLOR_COUNT + other;
        if (this.factories[from] === 0) continue;
        this.center[other] += this.factories[from];
        this.factories[from] = 0;
      }
      return taken;
    }
    const taken = this.center[color];
    this.center[color] = 0;
    return taken;
  }

  private giveTiles(player: PlayerId, dest: number, color: ColorIndex, taken: number): void {
    if (dest === 5) {
      this.overflow(player, color, taken);
      return;
    }
    const index = player * WALL_SIZE + dest;
    const space = dest + 1 - this.lineCount[index];
    const place = Math.min(space, taken);
    if (place > 0 && this.lineColor[index] === -1) this.lineColor[index] = color;
    this.lineCount[index] += place;
    this.overflow(player, color, taken - place);
  }

  private overflow(player: PlayerId, color: ColorIndex, count: number): void {
    for (let i = 0; i < count; i += 1) {
      const placed = this.placeOnFloor(player, { kind: "tile", color });
      if (!placed) this.lid[color] += 1;
    }
  }

  private placeOnFloor(player: PlayerId, slot: FloorSlot): boolean {
    const floor = this.floor[player];
    if (floor.length >= FLOOR_LIMIT) return false;
    floor.push(slot);
    return true;
  }

  private offersEmpty(): boolean {
    for (let i = 0; i < this.factories.length; i += 1) {
      if (this.factories[i] !== 0) return false;
    }
    for (let color = 0; color < COLOR_COUNT; color += 1) {
      if (this.center[color] !== 0) return false;
    }
    return true;
  }

  private wallPhase(): void {
    for (const player of [0, 1] as const) {
      for (let row = 0; row < WALL_SIZE; row += 1) {
        const index = player * WALL_SIZE + row;
        const capacity = row + 1;
        if (this.lineCount[index] !== capacity || this.lineColor[index] === -1) continue;
        const color = this.lineColor[index] as ColorIndex;
        const col = wallColumn(row, color);
        const cell = player * 25 + row * 5 + col;
        this.wall[cell] = 1;
        this.scores[player] += placementPoints(this.wall, player, row, col);
        this.lid[color] += capacity - 1;
        this.lineCount[index] = 0;
        this.lineColor[index] = -1;
      }
      const penalty = floorPenalty(this.floor[player].length);
      this.scores[player] = Math.max(0, this.scores[player] - penalty);
      for (const slot of this.floor[player]) {
        if (slot.kind === "tile") this.lid[slot.color] += 1;
      }
      this.floor[player] = [];
    }
  }

  private hasCompleteRow(): boolean {
    return this.completeRows(0) > 0 || this.completeRows(1) > 0;
  }

  private rowFilled(player: PlayerId, row: number): boolean {
    const base = player * 25 + row * 5;
    for (let col = 0; col < WALL_SIZE; col += 1) {
      if (this.wall[base + col] === 0) return false;
    }
    return true;
  }

  private applyEndBonuses(): void {
    for (const player of [0, 1] as const) {
      let columns = 0;
      for (let col = 0; col < WALL_SIZE; col += 1) {
        let filled = true;
        for (let row = 0; row < WALL_SIZE; row += 1) {
          if (this.wall[player * 25 + row * 5 + col] === 0) filled = false;
        }
        if (filled) columns += 1;
      }
      let colors = 0;
      for (let color = 0; color < COLOR_COUNT; color += 1) {
        let filled = true;
        for (let row = 0; row < WALL_SIZE; row += 1) {
          const col = wallColumn(row, color as ColorIndex);
          if (this.wall[player * 25 + row * 5 + col] === 0) filled = false;
        }
        if (filled) colors += 1;
      }
      this.scores[player] += this.completeRows(player) * 2 + columns * 7 + colors * 10;
    }
  }

  private decideWinner(): Winner {
    if (this.scores[0] !== this.scores[1]) return this.scores[0] > this.scores[1] ? 0 : 1;
    const rows0 = this.completeRows(0);
    const rows1 = this.completeRows(1);
    if (rows0 !== rows1) return rows0 > rows1 ? 0 : 1;
    return "shared";
  }

  private prepareNextRound(): void {
    this.markerInCenter = true;
    this.current = this.nextStarter;
    this.nextStarter = this.current;
    this.round += 1;
    this.refillFactories();
  }

  private drawTile(): ColorIndex | null {
    if (sumCounts(this.bag) === 0) {
      if (sumCounts(this.lid) === 0) return null;
      this.bag.set(this.lid);
      this.lid.fill(0);
    }
    const total = sumCounts(this.bag);
    const step = mulberryNext(this.rng);
    this.rng = step.state;
    let pick = step.roll % total;
    for (let color = 0; color < COLOR_COUNT; color += 1) {
      if (pick < this.bag[color]) {
        this.bag[color] -= 1;
        return color as ColorIndex;
      }
      pick -= this.bag[color];
    }
    return null;
  }
}

export function outcome(game: Game, perspective: PlayerId): number {
  const judged = game.over ? game : endedCopy(game);
  const mine = judged.scores[perspective];
  const opp = judged.scores[otherPlayer(perspective)];
  const margin = Math.max(-1, Math.min(1, (mine - opp) / 50));
  let win = 0;
  if (judged.winner === perspective) win = 1;
  else if (judged.winner === otherPlayer(perspective)) win = -1;
  return 0.5 * win + 0.5 * margin;
}

function endedCopy(game: Game): Game {
  const copy = game.clone();
  copy.forceEnd();
  return copy;
}
