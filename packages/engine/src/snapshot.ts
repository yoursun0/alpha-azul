import type { FloorSlot, Game, Winner } from "./game";
import { encodeObservation } from "./observe";

export interface GameSnapshot {
  factories: number[];
  center: number[];
  markerInCenter: boolean;
  lineColor: number[];
  lineCount: number[];
  wall: number[];
  floor: [string[], string[]];
  scores: number[];
  bag: number[];
  lid: number[];
  current: number;
  nextStarter: number;
  round: number;
  over: boolean;
  winner: Winner | null;
  rng: number;
  tileCount: number;
  obs: number[];
}

function floorToken(slot: FloorSlot): string {
  switch (slot.kind) {
    case "tile":
      return String(slot.color);
    case "marker":
      return "m";
    default: {
      const neverSlot: never = slot;
      return neverSlot;
    }
  }
}

export function snapshot(game: Game): GameSnapshot {
  return {
    factories: Array.from(thisFactories(game)),
    center: Array.from(game.center),
    markerInCenter: game.markerInCenter,
    lineColor: Array.from(game.lineColor),
    lineCount: Array.from(game.lineCount),
    wall: Array.from(game.wall),
    floor: [game.floor[0].map(floorToken), game.floor[1].map(floorToken)],
    scores: Array.from(game.scores),
    bag: Array.from(game.bag),
    lid: Array.from(game.lid),
    current: game.current,
    nextStarter: game.nextStarter,
    round: game.round,
    over: game.over,
    winner: game.winner,
    rng: game.rng,
    tileCount: game.tileCount(),
    obs: Array.from(encodeObservation(game)),
  };
}

function thisFactories(game: Game): Int16Array {
  return game.factories;
}
