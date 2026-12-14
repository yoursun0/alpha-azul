import {
  ACTION_SPACE,
  type Game,
  ROLLOUT_ROUND_CAP,
  type PlayerId,
  outcome,
} from "./game";
import { chooseHeuristic, chooseRandom } from "./heuristic";
import { Rng } from "./rng";

export interface SearchMove {
  id: number;
  visits: number;
  /** Mean value for the player who chose the move. */
  q: number;
  prior: number;
}

export interface SearchResult {
  moves: SearchMove[];
  bestId: number;
  /** Root value for the player about to move, from the backed-up search. */
  value: number;
}

export interface EvaluateFn {
  (game: Game): { policy: Float32Array; value: number };
}

export interface SearchOptions {
  sims: number;
  seed: number;
  /** When set, PUCT uses the net and does not roll out. */
  evaluate?: EvaluateFn;
  /** Root Dirichlet noise. Analysis and arena leave this off. */
  noise?: { alpha: number; epsilon: number } | null;
  c?: number;
}

interface Edge {
  id: number;
  prior: number;
  visits: number;
  valueSum: number;
}

interface Node {
  game: Game;
  toMove: PlayerId;
  expanded: boolean;
  edges: Edge[];
  children: Array<Node | null>;
}

/**
 * Vanilla UCT with random rollouts, or PUCT when `evaluate` is provided.
 * Noise defaults off.
 */
export function search(rootGame: Game, options: SearchOptions): SearchResult {
  const rng = new Rng(options.seed >>> 0);
  const c = options.c ?? (options.evaluate ? 1.5 : 1.25);
  const root: Node = {
    game: rootGame.clone(),
    toMove: rootGame.current,
    expanded: false,
    edges: [],
    children: [],
  };
  expand(root, options.evaluate);
  if (options.noise && root.edges.length > 0) {
    mixNoise(root, options.noise.alpha, options.noise.epsilon, rng);
  }

  const sims = root.edges.length === 0 ? 0 : options.sims;
  for (let sim = 0; sim < sims; sim += 1) {
    simulate(root, rng, options.evaluate, c);
  }

  const moves: SearchMove[] = root.edges.map((edge) => ({
    id: edge.id,
    visits: edge.visits,
    q: edge.visits === 0 ? 0 : edge.valueSum / edge.visits,
    prior: edge.prior,
  }));
  moves.sort((a, b) => b.visits - a.visits || b.q - a.q || a.id - b.id);
  const bestId = moves.length > 0 ? moves[0].id : -1;
  let valueSum = 0;
  let visits = 0;
  for (const edge of root.edges) {
    valueSum += edge.valueSum;
    visits += edge.visits;
  }
  return { moves, bestId, value: visits === 0 ? 0 : valueSum / visits };
}

export function policyFromVisits(result: SearchResult, temperature: number): Float32Array {
  const policy = new Float32Array(ACTION_SPACE);
  if (result.moves.length === 0) return policy;
  if (temperature <= 1e-6) {
    let bestVisits = -1;
    const leaders: number[] = [];
    for (const move of result.moves) {
      if (move.visits > bestVisits) {
        bestVisits = move.visits;
        leaders.length = 0;
        leaders.push(move.id);
      } else if (move.visits === bestVisits) {
        leaders.push(move.id);
      }
    }
    const share = 1 / leaders.length;
    for (const id of leaders) policy[id] = share;
    return policy;
  }
  let total = 0;
  for (const move of result.moves) {
    const weight = move.visits ** (1 / temperature);
    policy[move.id] = weight;
    total += weight;
  }
  if (total > 0) {
    for (let id = 0; id < ACTION_SPACE; id += 1) policy[id] /= total;
  }
  return policy;
}

function simulate(node: Node, rng: Rng, evaluate: EvaluateFn | undefined, c: number): number {
  if (node.game.over || node.game.round > ROLLOUT_ROUND_CAP) {
    return terminal(node.game, node.toMove);
  }
  if (!node.expanded) {
    const value = expand(node, evaluate);
    if (evaluate) return value ?? terminal(node.game, node.toMove);
    return rollout(node.game, node.toMove, rng);
  }
  if (node.edges.length === 0) return terminal(node.game, node.toMove);

  const parentVisits = Math.max(
    1,
    node.edges.reduce((sum, edge) => sum + edge.visits, 0),
  );
  let bestScore = -Infinity;
  const tied: number[] = [];
  for (let i = 0; i < node.edges.length; i += 1) {
    const score = evaluate
      ? puct(node.edges[i], parentVisits, c)
      : uct(node.edges[i], parentVisits, c);
    if (score > bestScore + 1e-9) {
      bestScore = score;
      tied.length = 0;
      tied.push(i);
    } else if (Math.abs(score - bestScore) <= 1e-9) {
      tied.push(i);
    }
  }
  const chosen = tied[rng.int(tied.length)];
  const edge = node.edges[chosen];
  let child = node.children[chosen];
  if (child === null) {
    const next = node.game.clone();
    next.apply(edge.id);
    child = {
      game: next,
      toMove: next.current,
      expanded: false,
      edges: [],
      children: [],
    };
    node.children[chosen] = child;
  }
  const childValue = simulate(child, rng, evaluate, c);
  const forMover = child.toMove === node.toMove ? childValue : -childValue;
  edge.visits += 1;
  edge.valueSum += forMover;
  return forMover;
}

function expand(node: Node, evaluate: EvaluateFn | undefined): number | null {
  if (node.expanded) return null;
  const ids = node.game.legalActionIds();
  const priors = new Float32Array(ids.length);
  let value: number | null = null;
  if (evaluate && ids.length > 0 && !node.game.over) {
    const result = evaluate(node.game);
    value = result.value;
    const judged = maskPolicy(result.policy, ids);
    priors.set(judged);
  } else if (ids.length > 0) {
    priors.fill(1 / ids.length);
  }
  node.edges = ids.map((id, index) => ({
    id,
    prior: priors[index],
    visits: 0,
    valueSum: 0,
  }));
  node.children = ids.map(() => null);
  node.expanded = true;
  return value;
}

function maskPolicy(policy: Float32Array, ids: number[]): Float32Array {
  const masked = new Float32Array(ids.length);
  let total = 0;
  for (let i = 0; i < ids.length; i += 1) {
    const value = Math.max(0, policy[ids[i]] ?? 0);
    masked[i] = value;
    total += value;
  }
  if (total <= 0) {
    masked.fill(1 / ids.length);
    return masked;
  }
  for (let i = 0; i < masked.length; i += 1) masked[i] /= total;
  return masked;
}

function uct(edge: Edge, parentVisits: number, c: number): number {
  if (edge.visits === 0) return Number.POSITIVE_INFINITY;
  const q = edge.valueSum / edge.visits;
  return q + c * Math.sqrt(Math.log(parentVisits) / edge.visits);
}

function puct(edge: Edge, parentVisits: number, c: number): number {
  const q = edge.visits === 0 ? 0 : edge.valueSum / edge.visits;
  return q + (c * edge.prior * Math.sqrt(parentVisits)) / (1 + edge.visits);
}

function rollout(game: Game, perspective: PlayerId, rng: Rng): number {
  const copy = game.clone();
  let guard = 0;
  // The opening has about 100 legal drafts, so a uniform rollout cannot
  // separate them in 200 simulations. The tree stays UCT; the default
  // policy is the greedy player, with an occasional random draft.
  while (!copy.over && copy.round <= ROLLOUT_ROUND_CAP && guard < 400) {
    const id = rng.float() < 0.15 ? chooseRandom(copy, rng) : chooseHeuristic(copy, rng);
    copy.apply(id);
    guard += 1;
  }
  return terminal(copy, perspective);
}

function terminal(game: Game, perspective: PlayerId): number {
  if (game.over) return outcome(game, perspective);
  const copy = game.clone();
  copy.forceEnd();
  return outcome(copy, perspective);
}

function mixNoise(node: Node, alpha: number, epsilon: number, rng: Rng): void {
  const noise = dirichlet(
    node.edges.map(() => alpha),
    rng,
  );
  for (let i = 0; i < node.edges.length; i += 1) {
    node.edges[i].prior = (1 - epsilon) * node.edges[i].prior + epsilon * noise[i];
  }
}

/** Gamma(shape, 1) via Marsaglia-Tsang for shape >= 1, with a boost for smaller shapes. */
function gammaSample(shape: number, rng: Rng): number {
  if (shape < 1) {
    const boosted = gammaSample(shape + 1, rng);
    const uniform = Math.max(rng.float(), 1e-12);
    return boosted * uniform ** (1 / shape);
  }
  const d = shape - 1 / 3;
  const c = 1 / Math.sqrt(9 * d);
  for (;;) {
    let x: number;
    let v: number;
    do {
      x = normal(rng);
      v = 1 + c * x;
    } while (v <= 0);
    v = v * v * v;
    const u = rng.float();
    if (u < 1 - 0.0331 * (x * x) * (x * x)) return d * v;
    if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
  }
}

function normal(rng: Rng): number {
  const u1 = Math.max(rng.float(), 1e-12);
  const u2 = rng.float();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(Math.PI * 2 * u2);
}

function dirichlet(alpha: number[], rng: Rng): number[] {
  const samples = alpha.map((shape) => gammaSample(shape, rng));
  const total = samples.reduce((sum, value) => sum + value, 0);
  return samples.map((value) => value / total);
}
