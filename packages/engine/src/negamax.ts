import { ACTION_SPACE, type ColorIndex, FACTORY_COUNT, FLOOR_LIMIT, type Game, type PlayerId, WALL_SIZE, decodeAction, floorPenalty, otherPlayer, wallColumn } from "./game";
import { ALPHA_WEIGHTS, type EvalWeights, colorSupply, evaluate, neighborPoints } from "./eval";
import type { MoveLabel } from "./labels";

const INF = 1_000_000_000;
const TT_BITS = 16;
const TT_SIZE = 1 << TT_BITS;
const EXACT = 1;
const LOWER = 2;
const UPPER = 3;
const BEST_GAP = 40;
const INACCURACY_GAP = 200;
const MISTAKE_GAP = 500;

export interface AlphaMove {
  id: number;
  /** Centipoints for the seat that was about to move at the root. */
  value: number;
}

export interface AlphaResult {
  bestId: number;
  value: number;
  depth: number;
  nodes: number;
  moves: AlphaMove[];
}

export interface AlphaOptions {
  /** Iterative deepening stops after this many plies. */
  maxDepth?: number;
  /** Wall-clock budget. Omit it to always finish `maxDepth`. */
  millis?: number;
  /** How many moves each inner node keeps after ordering. The root keeps every legal move. */
  beam?: number;
  weights?: EvalWeights;
  /** Score every root move on a full window. The bot leaves this off; review turns it on. */
  exactRoot?: boolean;
  /** Transposition table. Tests compare a run with it off. */
  table?: boolean;
  /**
   * Move probabilities from the Faïence net, indexed by action id.
   * Added only to root moves whose search value is exact, so a close choice
   * can follow the winner's move and a clearly worse move cannot.
   */
  prior?: ArrayLike<number> | null;
}

export interface AlphaJudgement {
  label: MoveLabel;
  /** How many centipoints the played move sits below the chosen move. */
  gap: number;
  bestId: number;
}

interface SearchCtx {
  weights: EvalWeights;
  beam: number;
  deadline: number;
  finishDepth: boolean;
  stopped: boolean;
  nodes: number;
  table: boolean;
  generation: number;
  killers: Int16Array;
  history: Int32Array;
}

const ttKey = new Int32Array(TT_SIZE);
const ttDepth = new Int16Array(TT_SIZE);
const ttValue = new Int32Array(TT_SIZE);
const ttFlag = new Uint8Array(TT_SIZE);
const ttMove = new Int16Array(TT_SIZE);
const ttGen = new Uint16Array(TT_SIZE);
let generation = 1;

/**
 * Negamax with alpha-beta for the seat about to move.
 * Azul is not strictly alternating: the seat that takes the first-player token
 * drafts again at the start of the next round, so that edge does not flip the sign.
 */
const PRIOR_CAP = 180;

function priorBonus(prior: ArrayLike<number> | null, id: number): number {
  if (!prior) return 0;
  const probability = prior[id] ?? 0;
  if (probability <= 0) return 0;
  return Math.round(Math.min(1, probability) * PRIOR_CAP);
}

export function chooseAlpha(game: Game, options: AlphaOptions = {}): AlphaResult {
  const weights = options.weights ?? ALPHA_WEIGHTS;
  const maxDepth = options.maxDepth ?? 6;
  const beam = options.beam ?? 12;
  const exactRoot = options.exactRoot ?? false;
  const prior = options.prior ?? null;
  const deadline = options.millis === undefined ? Number.POSITIVE_INFINITY : performance.now() + options.millis;
  const ctx = makeCtx(weights, beam, deadline, options.table ?? true);
  const rootIds = rankMoves(game, ctx, 0, -1, true, prior);
  if (rootIds.length === 0) throw new Error("no legal moves");

  let bestId = rootIds[0];
  let bestValue = 0;
  let doneDepth = 0;
  let completed: AlphaMove[] = [];

  for (let depth = 1; depth <= maxDepth; depth += 1) {
    ctx.finishDepth = depth === 1;
    ctx.stopped = false;
    const ranked = rankMoves(game, ctx, depth, bestId, true, prior);
    let alpha = -INF;
    const iteration: AlphaMove[] = [];
    let iterationBest = ranked[0];
    let iterationValue = -INF;

    for (let i = 0; i < ranked.length; i += 1) {
      if (!ctx.finishDepth && iteration.length > 0 && performance.now() > ctx.deadline) {
        ctx.stopped = true;
        break;
      }
      const id = ranked[i];
      const child = game.clone();
      child.apply(id);
      const alphaBefore = alpha;
      const openedFull = exactRoot || i === 0;
      const score = rootScore(game.current, child, depth - 1, alphaBefore, ctx, openedFull);
      if (ctx.stopped) break;
      const exact = openedFull || score > alphaBefore;
      const value = exact ? score + priorBonus(prior, id) : score;
      iteration.push({ id, value });
      if (value > iterationValue || (value === iterationValue && id < iterationBest)) {
        iterationValue = value;
        iterationBest = id;
      }
      if (!exactRoot && score > alpha) alpha = score;
    }

    if (ctx.stopped && depth > 1) break;
    bestId = iterationBest;
    bestValue = iterationValue;
    doneDepth = depth;
    completed = iteration;
  }

  completed.sort((a, b) => b.value - a.value || a.id - b.id);
  if (completed.length > 0) {
    bestId = completed[0].id;
    bestValue = completed[0].value;
  }
  return { bestId, value: bestValue, depth: doneDepth, nodes: ctx.nodes, moves: completed };
}

export function judgeAlpha(result: AlphaResult, playedId: number): AlphaJudgement {
  if (result.moves.length === 0 || result.bestId < 0) throw new Error("alpha returned no moves");
  const played = result.moves.find((move) => move.id === playedId);
  const gap = result.value - (played ? played.value : result.value - 10_000);
  let label: MoveLabel;
  if (gap <= BEST_GAP) label = "best";
  else if (gap < INACCURACY_GAP) label = "inaccuracy";
  else if (gap < MISTAKE_GAP) label = "mistake";
  else label = "blunder";
  return { label, gap, bestId: result.bestId };
}

function makeCtx(weights: EvalWeights, beam: number, deadline: number, table: boolean): SearchCtx {
  generation += 1;
  if (generation === 65535) {
    ttGen.fill(0);
    generation = 1;
  }
  const ctx: SearchCtx = {
    weights,
    beam,
    deadline,
    finishDepth: false,
    stopped: false,
    nodes: 0,
    table,
    generation,
    killers: new Int16Array(64),
    history: new Int32Array(ACTION_SPACE),
  };
  ctx.killers.fill(-1);
  return ctx;
}

function rootScore(us: PlayerId, child: Game, depth: number, alpha: number, ctx: SearchCtx, full: boolean): number {
  if (full) return childValue(us, child, depth, alpha, INF, ctx);
  const scout = childValue(us, child, depth, alpha, alpha + 1, ctx);
  if (!ctx.stopped && scout > alpha && scout < INF) return childValue(us, child, depth, alpha, INF, ctx);
  return scout;
}

function childValue(us: PlayerId, child: Game, depth: number, alpha: number, beta: number, ctx: SearchCtx): number {
  if (child.over || child.current === us) return negamax(child, depth, alpha, beta, us, ctx);
  return -negamax(child, depth, -beta, -alpha, child.current, ctx);
}

function negamax(game: Game, depth: number, alpha: number, beta: number, us: PlayerId, ctx: SearchCtx): number {
  if (game.over || depth <= 0) return evaluate(game, us, ctx.weights);

  const hash = ctx.table ? hashGame(game) : 0;
  const hit = ctx.table ? probe(ctx, hash) : null;
  if (hit && hit.depth >= depth) {
    if (hit.flag === EXACT) return hit.value;
    if (hit.flag === LOWER && hit.value > alpha) alpha = hit.value;
    if (hit.flag === UPPER && hit.value < beta) beta = hit.value;
    if (alpha >= beta) return hit.value;
  }

  if (!ctx.finishDepth && (ctx.nodes & 63) === 0 && performance.now() > ctx.deadline) {
    ctx.stopped = true;
    return evaluate(game, us, ctx.weights);
  }
  ctx.nodes += 1;

  const moves = rankMoves(game, ctx, depth, hit?.move ?? -1, false);
  const alphaOrig = alpha;
  let best = -INF;
  let bestMove = moves[0] ?? -1;

  for (let i = 0; i < moves.length; i += 1) {
    const id = moves[i];
    const child = game.clone();
    child.apply(id);
    let score: number;
    if (i === 0) score = childValue(us, child, depth - 1, alpha, beta, ctx);
    else {
      score = childValue(us, child, depth - 1, alpha, alpha + 1, ctx);
      if (!ctx.stopped && score > alpha && score < beta) score = childValue(us, child, depth - 1, alpha, beta, ctx);
    }
    if (ctx.stopped) return best > -INF ? best : score;
    if (score > best) {
      best = score;
      bestMove = id;
    }
    if (best > alpha) alpha = best;
    if (alpha >= beta) {
      remember(ctx, depth, bestMove);
      break;
    }
  }

  if (ctx.stopped || bestMove < 0) return best;
  let flag = EXACT;
  if (best <= alphaOrig) flag = UPPER;
  else if (best >= beta) flag = LOWER;
  store(ctx, hash, depth, best, flag, bestMove);
  return best;
}

function rankMoves(
  game: Game,
  ctx: SearchCtx,
  depth: number,
  ttMove: number,
  root: boolean,
  prior: ArrayLike<number> | null = null,
): number[] {
  const ids = game.legalActionIds();
  const scored = ids.map((id) => ({
    id,
    score: root ? quietValue(game, id, ctx.weights) + priorBonus(prior, id) * 4 : orderScore(game, id),
  }));
  scored.sort((a, b) => b.score - a.score || ctx.history[b.id] - ctx.history[a.id] || a.id - b.id);
  const ordered = scored.map((entry) => entry.id);
  if (!root && depth < 32) {
    hoist(ordered, ctx.killers[depth * 2 + 1]);
    hoist(ordered, ctx.killers[depth * 2]);
  }
  if (ttMove >= 0) hoist(ordered, ttMove);
  if (root) return ordered;
  const width = Math.max(1, Math.min(ctx.beam, ordered.length));
  return ordered.slice(0, width);
}

function quietValue(game: Game, id: number, weights: EvalWeights): number {
  const child = game.clone();
  child.apply(id);
  if (child.over || child.current === game.current) return evaluate(child, game.current, weights);
  return -evaluate(child, child.current, weights);
}

function orderScore(game: Game, id: number): number {
  const action = decodeAction(id);
  const player = game.current;
  const taken = game.sourceCount(action.source, action.color);
  const marker = action.source === FACTORY_COUNT && game.markerInCenter ? 1 : 0;
  if (action.dest === 5) {
    const occupants = game.floor[player].length + marker;
    const penalty = floorPenalty(Math.min(FLOOR_LIMIT, occupants + taken)) - floorPenalty(occupants);
    return -penalty * 120 - taken * 15 - marker * 40;
  }
  const row = action.dest;
  const have = game.lineCount[player * WALL_SIZE + row];
  const space = row + 1 - have;
  const place = Math.min(space, taken);
  const overflow = taken - place;
  let score = place * 40 + have * 6;
  if (have + place === row + 1) {
    const col = wallColumn(row, action.color);
    score += 220 + neighborPoints(game.wall, player, row, col) * 30;
    let beside = 0;
    const base = player * 25 + row * 5;
    for (let c = 0; c < WALL_SIZE; c += 1) if (c !== col && game.wall[base + c] === 1) beside += 1;
    if (beside >= 4) score += 700;
  }
  if (overflow > 0) {
    const occupants = game.floor[player].length + marker;
    const penalty = floorPenalty(Math.min(FLOOR_LIMIT, occupants + overflow)) - floorPenalty(occupants);
    score -= penalty * 110;
  } else if (marker) score -= 30;
  score += denialRank(game, action.color);
  if (row === 0) score += 80;
  else if (row === 1) score += 45;
  const col = wallColumn(row, action.color);
  if (col === 0 || col === 4) score -= 15;
  else score += 20;
  const late = game.round >= 5;
  if (colorSupply(game, action.color, late) < space) score -= 160;
  return score;
}

function denialRank(game: Game, color: ColorIndex): number {
  const opp = otherPlayer(game.current);
  let bonus = 0;
  for (let row = 0; row < WALL_SIZE; row += 1) {
    const index = opp * WALL_SIZE + row;
    const count = game.lineCount[index];
    if (count <= 0 || game.lineColor[index] !== color || count >= row + 1) continue;
    if (row > 0 && count === row) {
      bonus += 80 + neighborPoints(game.wall, opp, row, wallColumn(row, color)) * 25;
    } else {
      bonus += 24;
    }
  }
  return bonus;
}

function remember(ctx: SearchCtx, depth: number, move: number): void {
  if (move < 0 || depth >= 32) return;
  const slot = depth * 2;
  if (ctx.killers[slot] !== move) {
    ctx.killers[slot + 1] = ctx.killers[slot];
    ctx.killers[slot] = move;
  }
  ctx.history[move] += depth * depth;
}

function hoist(ids: number[], id: number): void {
  if (id < 0) return;
  const at = ids.indexOf(id);
  if (at > 0) {
    ids.splice(at, 1);
    ids.unshift(id);
  }
}

function probe(ctx: SearchCtx, hash: number): { depth: number; value: number; flag: number; move: number } | null {
  const idx = hash & (TT_SIZE - 1);
  if (ttGen[idx] !== ctx.generation || ttKey[idx] !== hash) return null;
  return { depth: ttDepth[idx], value: ttValue[idx], flag: ttFlag[idx], move: ttMove[idx] };
}

function store(ctx: SearchCtx, hash: number, depth: number, value: number, flag: number, move: number): void {
  if (!ctx.table || ctx.stopped) return;
  const idx = hash & (TT_SIZE - 1);
  const kept = ttGen[idx] === ctx.generation ? ttDepth[idx] : -1;
  if (kept > depth) return;
  ttGen[idx] = ctx.generation;
  ttKey[idx] = hash;
  ttDepth[idx] = depth;
  ttValue[idx] = value;
  ttFlag[idx] = flag;
  ttMove[idx] = move;
}

function hashGame(game: Game): number {
  let hash = 0x811c9dc5;
  const mix = (value: number) => {
    hash = Math.imul(hash ^ value, 0x01000193);
  };
  for (let i = 0; i < game.factories.length; i += 1) mix(game.factories[i] + 1);
  for (let i = 0; i < game.center.length; i += 1) mix(game.center[i] + 1);
  mix(game.markerInCenter ? 2 : 1);
  for (let i = 0; i < game.lineColor.length; i += 1) mix(game.lineColor[i] + 2);
  for (let i = 0; i < game.lineCount.length; i += 1) mix(game.lineCount[i] + 1);
  for (let i = 0; i < game.wall.length; i += 1) mix(game.wall[i] + 1);
  for (const player of [0, 1] as const) {
    mix(game.floor[player].length + 1);
    for (const slot of game.floor[player]) {
      if (slot.kind === "marker") mix(8);
      else mix(slot.color + 1);
    }
  }
  mix(game.scores[0] + 256);
  mix(game.scores[1] + 256);
  for (let i = 0; i < game.bag.length; i += 1) mix(game.bag[i] + 1);
  for (let i = 0; i < game.lid.length; i += 1) mix(game.lid[i] + 1);
  mix(game.current + 1);
  mix(game.nextStarter + 1);
  mix(game.round + 1);
  mix(game.rng);
  return hash | 0;
}
