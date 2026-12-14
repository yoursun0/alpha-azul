import {
  COLOR_COUNT,
  FACTORY_COUNT,
  type ColorIndex,
  type Game,
  type PlayerId,
  TILES_PER_COLOR,
  TILES_PER_FACTORY,
  WALL_SIZE,
  otherPlayer,
  wallColumn,
} from "./game";

/** Flat feature width. Factories, center, both boards, supply. */
export const OBS_SIZE = 249;

const PER_PLAYER =
  WALL_SIZE * (COLOR_COUNT + 1) +
  WALL_SIZE * WALL_SIZE +
  WALL_SIZE +
  WALL_SIZE +
  COLOR_COUNT +
  COLOR_COUNT * WALL_SIZE +
  COLOR_COUNT +
  1 +
  1 +
  1;

export function encodeObservation(game: Game, perspective: PlayerId = game.current): Float32Array {
  const features = new Float32Array(OBS_SIZE);
  let index = 0;
  const write = (value: number) => {
    features[index] = value;
    index += 1;
  };

  for (let factory = 0; factory < FACTORY_COUNT; factory += 1) {
    for (let color = 0; color < COLOR_COUNT; color += 1) {
      write(game.factories[factory * COLOR_COUNT + color] / TILES_PER_FACTORY);
    }
  }
  for (let color = 0; color < COLOR_COUNT; color += 1) {
    write(game.center[color] / TILES_PER_COLOR);
  }
  write(game.markerInCenter ? 1 : 0);

  writePlayer(game, perspective, write);
  writePlayer(game, otherPlayer(perspective), write);

  write(game.nextStarter === perspective ? 1 : 0);
  write(game.round / 10);
  for (let color = 0; color < COLOR_COUNT; color += 1) write(game.bag[color] / TILES_PER_COLOR);
  for (let color = 0; color < COLOR_COUNT; color += 1) write(game.lid[color] / TILES_PER_COLOR);

  if (index !== OBS_SIZE) {
    throw new Error(`observation width ${index} !== ${OBS_SIZE}`);
  }
  return features;
}

function writePlayer(
  game: Game,
  player: PlayerId,
  write: (value: number) => void,
): void {
  for (let row = 0; row < WALL_SIZE; row += 1) {
    const line = player * WALL_SIZE + row;
    const color = game.lineColor[line];
    for (let candidate = 0; candidate < COLOR_COUNT; candidate += 1) {
      write(color === candidate ? 1 : 0);
    }
    write(game.lineCount[line] / (row + 1));
  }

  for (let cell = 0; cell < WALL_SIZE * WALL_SIZE; cell += 1) {
    write(game.wall[player * 25 + cell]);
  }

  const rowFill = [0, 0, 0, 0, 0];
  const colFill = [0, 0, 0, 0, 0];
  const colorFill = [0, 0, 0, 0, 0];
  for (let row = 0; row < WALL_SIZE; row += 1) {
    for (let col = 0; col < WALL_SIZE; col += 1) {
      if (game.wall[player * 25 + row * 5 + col] === 0) continue;
      rowFill[row] += 1;
      colFill[col] += 1;
      colorFill[(col - row + WALL_SIZE) % WALL_SIZE] += 1;
    }
  }
  for (const count of rowFill) write(count / WALL_SIZE);
  for (const count of colFill) write(count / WALL_SIZE);
  for (const count of colorFill) write(count / WALL_SIZE);

  for (let color = 0; color < COLOR_COUNT; color += 1) {
    let missing = -1;
    for (let row = 0; row < WALL_SIZE; row += 1) {
      const col = wallColumn(row, color as ColorIndex);
      if (game.wall[player * 25 + row * 5 + col] === 0) {
        missing = row;
        break;
      }
    }
    for (let row = 0; row < WALL_SIZE; row += 1) write(missing === row ? 1 : 0);
  }

  const floorColors = [0, 0, 0, 0, 0];
  let marker = 0;
  for (const slot of game.floor[player]) {
    switch (slot.kind) {
      case "tile":
        floorColors[slot.color] += 1;
        break;
      case "marker":
        marker = 1;
        break;
      default: {
        const neverSlot: never = slot;
        throw new Error(`unknown floor slot ${String(neverSlot)}`);
      }
    }
  }
  for (const count of floorColors) write(count / 7);
  write(marker);
  write(game.floor[player].length / 7);
  write(game.scores[player] / 100);
}

if (PER_PLAYER !== 103) {
  throw new Error(`per-player feature width ${PER_PLAYER} !== 103`);
}
