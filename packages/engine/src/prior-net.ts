import { ACTION_SPACE, type Game } from "./game";
import { OBS_SIZE, encodeObservation } from "./observe";
import {
  FAIENCE_CHECK_LEGAL,
  FAIENCE_CHECK_OBS,
  FAIENCE_CHECK_POLICY,
  FAIENCE_CHECK_VALUE,
  FAIENCE_HIDDEN,
  FAIENCE_PACKED,
} from "./faience-net";

export { FAIENCE_CHECK_LEGAL, FAIENCE_CHECK_OBS, FAIENCE_CHECK_POLICY, FAIENCE_CHECK_VALUE, FAIENCE_HIDDEN };

interface PackedNet {
  hidden: number;
  obs: number;
  actions: number;
  w1: Float32Array;
  b1: Float32Array;
  w2: Float32Array;
  b2: Float32Array;
  wp: Float32Array;
  bp: Float32Array;
  wv: Float32Array;
  bv: number;
}

let packed: PackedNet | null | undefined;

function decodePack(): PackedNet | null {
  if (packed !== undefined) return packed;
  if (FAIENCE_HIDDEN <= 0 || FAIENCE_PACKED.length === 0) {
    packed = null;
    return null;
  }
  const binary = globalThis.atob(FAIENCE_PACKED);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const hidden = view.getInt32(0, true);
  const obs = view.getInt32(4, true);
  const actions = view.getInt32(8, true);
  if (hidden !== FAIENCE_HIDDEN || obs !== OBS_SIZE || actions !== ACTION_SPACE) {
    throw new Error(`faience net header ${hidden}x${obs}->${actions} does not match this build`);
  }
  let offset = 12;
  const take = (count: number) => {
    const slice = new Float32Array(count);
    for (let i = 0; i < count; i += 1) {
      slice[i] = view.getFloat32(offset, true);
      offset += 4;
    }
    return slice;
  };
  const w1 = take(hidden * obs);
  const b1 = take(hidden);
  const w2 = take(hidden * hidden);
  const b2 = take(hidden);
  const wp = take(actions * hidden);
  const bp = take(actions);
  const wv = take(hidden);
  const bv = take(1)[0] ?? 0;
  packed = { hidden, obs, actions, w1, b1, w2, b2, wp, bp, wv, bv };
  return packed;
}

function linear(
  input: Float32Array,
  weight: Float32Array,
  bias: Float32Array,
  out: number,
  width: number,
  relu: boolean,
): Float32Array {
  const y = new Float32Array(out);
  for (let row = 0; row < out; row += 1) {
    let sum = bias[row];
    const base = row * width;
    for (let col = 0; col < width; col += 1) sum += input[col] * weight[base + col];
    y[row] = relu && sum < 0 ? 0 : sum;
  }
  return y;
}

/** Policy over `legal` action ids, and the tanh value, for one observation. */
export function faienceForward(
  obs: ArrayLike<number>,
  legal: ArrayLike<number>,
): { policy: Float32Array; value: number } | null {
  const net = decodePack();
  if (!net) return null;
  const input = new Float32Array(net.obs);
  for (let i = 0; i < net.obs; i += 1) input[i] = obs[i] ?? 0;
  const hidden1 = linear(input, net.w1, net.b1, net.hidden, net.obs, true);
  const hidden2 = linear(hidden1, net.w2, net.b2, net.hidden, net.hidden, true);
  const logits = linear(hidden2, net.wp, net.bp, net.actions, net.hidden, false);
  let value = net.bv;
  for (let i = 0; i < net.hidden; i += 1) value += hidden2[i] * net.wv[i];
  value = Math.tanh(value);

  const policy = new Float32Array(net.actions);
  let max = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < legal.length; i += 1) {
    const id = legal[i] ?? -1;
    if (id < 0 || id >= net.actions) continue;
    if (logits[id] > max) max = logits[id];
  }
  if (max === Number.NEGATIVE_INFINITY) return { policy, value };
  let sum = 0;
  for (let i = 0; i < legal.length; i += 1) {
    const id = legal[i] ?? -1;
    if (id < 0 || id >= net.actions) continue;
    const weight = Math.exp(logits[id] - max);
    policy[id] = weight;
    sum += weight;
  }
  if (sum > 0) {
    for (let i = 0; i < legal.length; i += 1) {
      const id = legal[i] ?? -1;
      if (id >= 0 && id < net.actions) policy[id] /= sum;
    }
  }
  return { policy, value };
}

/** One forward pass from the side about to move. Null until the Faïence pack is trained. */
export function faiencePolicy(game: Game): Float32Array | null {
  const legal = game.legalActionIds();
  if (legal.length === 0) return null;
  const forward = faienceForward(encodeObservation(game), legal);
  return forward ? forward.policy : null;
}
