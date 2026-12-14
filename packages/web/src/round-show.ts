import {
  WALL_SIZE,
  type ColorIndex,
  type Game,
  type PlayerId,
  type ScoreBeat,
} from "@kiln/engine";
import { COLOR_NAME } from "./tiles";

export interface ScoreFocus {
  player: PlayerId;
  phase: "aim" | "count";
  aimLine: number | null;
  aimFloor: number | null;
  target: { row: number; col: number } | null;
  run: Array<{ row: number; col: number }>;
  landed: { row: number; col: number } | null;
  pop: { row: number; col: number; text: string } | null;
  floorPop: { index: number; text: string } | null;
  pulseScore: boolean;
}

export interface RoundShow {
  game: Game;
  floorHidden: [number, number];
  focus: ScoreFocus;
  caption: string;
}

export function projectRound(
  staged: Game,
  beats: ScoreBeat[],
  applied: number,
  phase: "aim" | "count",
  seat: (player: PlayerId) => string,
): RoundShow {
  const game = staged.clone();
  const floorHidden: [number, number] = [0, 0];
  for (let i = 0; i < applied; i += 1) applyBeat(game, beats[i], floorHidden);
  const beat = phase === "aim" ? beats[applied] : beats[applied - 1];
  return {
    game,
    floorHidden,
    focus: focusFor(beat, phase),
    caption: captionFor(beat, seat),
  };
}

function applyBeat(game: Game, beat: ScoreBeat, floorHidden: [number, number]): void {
  switch (beat.kind) {
    case "place": {
      const index = beat.player * WALL_SIZE + beat.row;
      game.wall[beat.player * 25 + beat.row * 5 + beat.col] = 1;
      game.scores[beat.player] = beat.scoreAfter;
      game.lid[beat.color] += beat.row;
      game.lineCount[index] = 0;
      game.lineColor[index] = -1;
      return;
    }
    case "floor": {
      game.scores[beat.player] = beat.scoreAfter;
      const slot = game.floor[beat.player][beat.index];
      if (slot?.kind === "tile") game.lid[slot.color] += 1;
      floorHidden[beat.player] += 1;
      return;
    }
    case "bonus":
      game.scores[beat.player] = beat.scoreAfter;
      return;
    default: {
      const neverBeat: never = beat;
      return neverBeat;
    }
  }
}

function focusFor(beat: ScoreBeat, phase: "aim" | "count"): ScoreFocus {
  const focus: ScoreFocus = {
    player: beat.player,
    phase,
    aimLine: null,
    aimFloor: null,
    target: null,
    run: [],
    landed: null,
    pop: null,
    floorPop: null,
    pulseScore: phase === "count",
  };
  switch (beat.kind) {
    case "place":
      if (phase === "aim") {
        focus.aimLine = beat.row;
        focus.target = { row: beat.row, col: beat.col };
      } else {
        focus.landed = { row: beat.row, col: beat.col };
        focus.run = beat.cells;
        focus.pop = { row: beat.row, col: beat.col, text: `+${beat.points}` };
      }
      return focus;
    case "floor":
      if (phase === "aim") focus.aimFloor = beat.index;
      else focus.floorPop = { index: beat.index, text: `−${beat.points}` };
      return focus;
    case "bonus":
      focus.run = beat.cells;
      if (phase === "count") {
        const anchor = beat.cells[Math.floor(beat.cells.length / 2)] ?? beat.cells[0];
        if (anchor) focus.pop = { row: anchor.row, col: anchor.col, text: `+${beat.points}` };
      }
      return focus;
    default: {
      const neverBeat: never = beat;
      return neverBeat;
    }
  }
}

function captionFor(beat: ScoreBeat, seat: (player: PlayerId) => string): string {
  const who = seat(beat.player);
  switch (beat.kind) {
    case "place":
      return placeCaption(who, beat);
    case "floor":
      return `${who}: spill. −${beat.points}.`;
    case "bonus":
      return bonusCaption(who, beat);
    default: {
      const neverBeat: never = beat;
      return neverBeat;
    }
  }
}

function placeCaption(who: string, beat: Extract<ScoreBeat, { kind: "place" }>): string {
  const glaze = COLOR_NAME[beat.color];
  const onto = `${who}: ${glaze} on row ${beat.row + 1}.`;
  const parts: string[] = [];
  if (beat.rowRun > 1) parts.push(`row of ${beat.rowRun}`);
  if (beat.columnRun > 1) parts.push(`column of ${beat.columnRun}`);
  if (parts.length === 0) return `${onto} +1.`;
  const sentence = parts.join(" and ");
  const titled = sentence.charAt(0).toUpperCase() + sentence.slice(1);
  return `${onto} ${titled}, +${beat.points}.`;
}

function bonusCaption(who: string, beat: Extract<ScoreBeat, { kind: "bonus" }>): string {
  switch (beat.bonus) {
    case "row":
      return `${who}: complete grid row. +2.`;
    case "column":
      return `${who}: complete grid column. +7.`;
    case "color":
      return `${who}: every ${COLOR_NAME[beat.index as ColorIndex]}. +10.`;
    default: {
      const neverBonus: never = beat.bonus;
      return neverBonus;
    }
  }
}
