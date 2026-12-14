/** mulberry32. `state` is a uint32. Python ports this function exactly. */
export function mulberryNext(state: number): { state: number; roll: number } {
  let a = (state + 0x6d2b79f5) | 0;
  const t0 = Math.imul(a ^ (a >>> 15), 1 | a);
  const t1 = (t0 + Math.imul(t0 ^ (t0 >>> 7), 61 | t0)) ^ t0;
  const roll = (t1 ^ (t1 >>> 14)) >>> 0;
  return { state: a >>> 0, roll };
}

export class Rng {
  constructor(public state: number) {}

  nextU32(): number {
    const step = mulberryNext(this.state);
    this.state = step.state;
    return step.roll;
  }

  /** Uniform integer in [0, n). n must be > 0. */
  int(n: number): number {
    return this.nextU32() % n;
  }

  float(): number {
    return this.nextU32() / 4294967296;
  }
}
