import { useEffect, useState, type ReactElement } from "react";
import {
  COLOR_COUNT,
  FACTORY_COUNT,
  FLOOR_PENALTY,
  Game,
  Rng,
  WALL_SIZE,
  chooseAlpha,
  chooseHeuristic,
  chooseRandom,
  faiencePolicy,
  decodeAction,
  planRoundScore,
  search,
  wallColor,
  type ColorIndex,
  type FloorSlot,
  type PlayerId,
  type ScoreBeat,
} from "@kiln/engine";
import { projectRound, type ScoreFocus } from "./round-show";
import { COLOR_NAME, Marker, TileFace } from "./tiles";

type Mode = "hotseat" | "alpha" | "random" | "greedy" | "search";

const BOT_SIMS = 64;
const AIM_MS = 520;
const COUNT_MS = 880;

interface ScoringPlayback {
  staged: Game;
  beats: ScoreBeat[];
  applied: number;
  phase: "aim" | "count";
}

export function KilnApp() {
  const [seed, setSeed] = useState(1);
  const [mode, setMode] = useState<Mode>("alpha");
  const [history, setHistory] = useState<Game[]>(() => [Game.create(1)]);
  const [actions, setActions] = useState<number[]>([]);
  const [cursor, setCursor] = useState(0);
  const [picked, setPicked] = useState<{ source: number; color: ColorIndex } | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [scoring, setScoring] = useState<ScoringPlayback | null>(null);

  const shown = history[cursor];
  const live = cursor === history.length - 1;
  const counting = scoring !== null && live;
  const show = counting
    ? projectRound(scoring.staged, scoring.beats, scoring.applied, scoring.phase, (player) => seatLabel(player, mode))
    : null;
  const view = show?.game ?? shown;
  const canPlay = live && !shown.over && busy === null && !counting && (mode === "hotseat" || shown.current === 0);

  useEffect(() => {
    if (!scoring || scoring.phase !== "aim" || scoring.applied !== 0) return;
    document.querySelector(".score-banner")?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [scoring]);

  useEffect(() => {
    if (!scoring) return;
    const wait = scoring.phase === "aim" ? AIM_MS : COUNT_MS;
    const handle = window.setTimeout(() => {
      setScoring((current) => {
        if (!current) return null;
        if (current.phase === "aim") {
          return { ...current, phase: "count", applied: current.applied + 1 };
        }
        if (current.applied >= current.beats.length) return null;
        return { ...current, phase: "aim" };
      });
    }, wait);
    return () => window.clearTimeout(handle);
  }, [scoring]);

  useEffect(() => {
    if (scoring || !live || shown.over || mode === "hotseat" || shown.current === 0) return;
    let cancel = false;
    setBusy(thinkingLine(mode));
    const handle = window.setTimeout(() => {
      if (cancel) return;
      const salt = seed * 1000 + actions.length * 17 + 3;
      const id = botChoice(mode, shown, salt);
      commit(id);
      setBusy(null);
    }, 40);
    return () => {
      cancel = true;
      window.clearTimeout(handle);
    };
    // commit is recreated each render and closes over the latest history.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [live, shown, mode, seed, actions.length, scoring]);

  function commit(id: number) {
    const from = history[history.length - 1];
    const staged = from.clone();
    const roundOver = staged.stageDraft(id);
    const next = staged.clone();
    if (roundOver) next.resolveRound();
    const ply = actions.length;
    setHistory((current) => [...current, next]);
    setActions((current) => [...current, id]);
    setCursor(ply + 1);
    setPicked(null);
    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (roundOver && !reduceMotion) {
      const beats = planRoundScore(staged);
      if (beats.length > 0) {
        setScoring({ staged, beats, applied: 0, phase: "aim" });
        return;
      }
    }
    setScoring(null);
  }

  function deal(nextSeed: number) {
    const fresh = Game.create(nextSeed);
    setSeed(nextSeed);
    setHistory([fresh]);
    setActions([]);
    setCursor(0);
    setPicked(null);
    setBusy(null);
    setScoring(null);
  }

  function playPicked(dest: number) {
    if (!picked || !live || busy || counting || shown.over) return;
    const id = shown
      .legalActionIds()
      .find((candidate) => {
        const action = decodeAction(candidate);
        return action.source === picked.source && action.color === picked.color && action.dest === dest;
      });
    if (id === undefined) return;
    commit(id);
  }

  const status = show ? show.caption : statusLine(shown, mode, busy);

  return (
    <main className="app">
      <header className="top">
        <div>
          <h1 className="word">Alpha Azul</h1>
          <p className="lede">Draft five glazes from the dishes, fill a row, and set it into the grid.</p>
        </div>
        <div className="controls">
          <select
            aria-label="Who is sitting down"
            value={mode}
            onChange={(event) => {
              setMode(event.target.value as Mode);
              setBusy(null);
            }}
          >
            <option value="hotseat">Two at the table</option>
            <option value="alpha">Against Alpha Azul v1.1</option>
            <option value="random">Against chance</option>
            <option value="greedy">Against greed</option>
            <option value="search">Against search</option>
          </select>
          <button className="plaque primary" type="button" onClick={() => deal(seed + 1)}>
            New table
          </button>
        </div>
      </header>

      <div className={show ? "score-banner" : "live"} aria-live="polite">
        <span>{status}</span>
        {show ? (
          <button className="plaque" type="button" onClick={() => setScoring(null)}>
            Skip the count
          </button>
        ) : null}
      </div>

      <div className="table-layout">
      <section className="table-zone" aria-label="Dishes">
        <div className="dishes">
          {Array.from({ length: FACTORY_COUNT }, (_, index) => {
            const counts = view.factories.slice(index * COLOR_COUNT, index * COLOR_COUNT + COLOR_COUNT);
            if (total(counts) === 0) return null;
            return (
            <Dish
              key={index}
              index={index}
              counts={counts}
              picked={picked}
              legal={canPlay}
              onPick={(color) => setPicked({ source: index, color })}
            />
            );
          })}
        </div>
        <div className={`pool ${picked?.source === 5 ? "picked" : ""}`}>
          <div>
            <div className="dish-label">Center</div>
            <div className="tiles">
              {view.markerInCenter ? <Marker /> : null}
              <ColorGroups
                counts={view.center}
                source={5}
                picked={picked}
                enabled={canPlay}
                onPick={(color) => setPicked({ source: 5, color })}
              />
            </div>
          </div>
          <div className="supply">
            <span className="quiet">Bag {total(view.bag)}</span>
            <span className="quiet">Lid {total(view.lid)}</span>
            <span className="quiet">Round {view.round}</span>
          </div>
        </div>
      </section>

      <section className="boards">
        {([0, 1] as const).map((player) => (
          <PlayerBoard
            key={player}
            game={view}
            player={player}
            active={!counting && live && shown.current === player && !shown.over}
            seatLabel={seatLabel(player, mode)}
            picked={shown.current === player ? picked : null}
            enabled={!counting && live && !busy && !shown.over && (mode === "hotseat" || player === 0)}
            onDest={(dest) => playPicked(dest)}
            floorHidden={show?.floorHidden[player] ?? 0}
            focus={show && show.focus.player === player ? show.focus : null}
          />
        ))}
      </section>
      </div>

      {!counting && shown.over ? (
        <div className="banner" role="status">
          {winnerText(shown.winner, shown.scores[0], shown.scores[1], mode)}
        </div>
      ) : null}

      <section className="review" aria-label="Review">
        <div className="player-head">
          <h2>Drafts</h2>
          <span className="quiet">{busy ?? (live ? "Live position" : "Earlier draft")}</span>
        </div>
        <div className="scrub">
          <input
            type="range"
            min={0}
            max={Math.max(0, history.length - 1)}
            value={cursor}
            aria-label="Scrub through the game"
            onChange={(event) => {
              setCursor(Number(event.target.value));
              setPicked(null);
              setScoring(null);
            }}
          />
          <button className="plaque" type="button" onClick={() => setCursor(history.length - 1)} disabled={live}>
            Back to live
          </button>
        </div>
        <ul className="log">
          {actions.map((id, ply) => {
            const actor = history[ply].current;
            const action = decodeAction(id);
            const from = action.source === 5 ? "center" : `dish ${action.source + 1}`;
            const onto = action.dest === 5 ? "spill" : `row ${action.dest + 1}`;
            return (
              <li key={`${ply}-${id}`}>
                <button type="button" onClick={() => setCursor(ply + 1)}>
                  {seatLabel(actor, mode)}:
                  <TileFace color={action.color} thumb />
                  from {from} to {onto}
                </button>
              </li>
            );
          })}
        </ul>
        {live && picked ? (
          <div className="moves" aria-label="Legal placements">
            {shown.legalActionIds()
              .filter((id) => {
                const action = decodeAction(id);
                return action.source === picked.source && action.color === picked.color;
              })
              .map((id) => (
                <button key={id} type="button" onClick={() => commit(id)}>
                  {describe(id)}
                </button>
              ))}
          </div>
        ) : null}
      </section>
      <p className="quiet foot">You are {mode === "hotseat" ? "both seats, passing the table" : "the upper board"}.</p>
    </main>
  );
}

function Dish({
  index,
  counts,
  picked,
  legal,
  onPick,
}: {
  index: number;
  counts: ArrayLike<number>;
  picked: { source: number; color: ColorIndex } | null;
  legal: boolean;
  onPick: (color: ColorIndex) => void;
}) {
  return (
    <div className={`dish ${picked?.source === index ? "picked" : ""}`}>
      <span className="dish-index">{index + 1}</span>
      <div className="tiles">
        <ColorGroups counts={counts} source={index} picked={picked} enabled={legal} onPick={onPick} />
      </div>
    </div>
  );
}

function ColorGroups({
  counts,
  source,
  picked,
  enabled,
  onPick,
}: {
  counts: ArrayLike<number>;
  source: number;
  picked: { source: number; color: ColorIndex } | null;
  enabled: boolean;
  onPick: (color: ColorIndex) => void;
}) {
  const groups: ReactElement[] = [];
  for (let color = 0; color < COLOR_COUNT; color += 1) {
    const count = counts[color];
    if (count <= 0) continue;
    const colorIndex = color as ColorIndex;
    const chosen = picked?.source === source && picked.color === colorIndex;
    groups.push(
      <button
        key={color}
        type="button"
        className={`group ${enabled ? "legal" : ""} ${chosen ? "chosen" : ""}`}
        disabled={!enabled}
        aria-pressed={chosen}
        aria-label={`${count} ${COLOR_NAME[colorIndex]} from ${source === 5 ? "the center" : `dish ${source + 1}`}`}
        onClick={() => onPick(colorIndex)}
      >
        {Array.from({ length: count }, (_, tile) => (
          <TileFace key={tile} color={colorIndex} />
        ))}
      </button>,
    );
  }
  return groups;
}

function PlayerBoard({
  game,
  player,
  active,
  seatLabel: label,
  picked,
  enabled,
  onDest,
  floorHidden,
  focus,
}: {
  game: Game;
  player: PlayerId;
  active: boolean;
  seatLabel: string;
  picked: { source: number; color: ColorIndex } | null;
  enabled: boolean;
  onDest: (dest: number) => void;
  floorHidden: number;
  focus: ScoreFocus | null;
}) {
  const legalDest = new Set<number>();
  if (picked && enabled && game.current === player) {
    for (const id of game.legalActionIds()) {
      const action = decodeAction(id);
      if (action.source === picked.source && action.color === picked.color) legalDest.add(action.dest);
    }
  }
  return (
    <article className={active ? "player active" : "player"}>
      <div className="player-head">
        <h2>{label}</h2>
        <div className={focus?.pulseScore ? "score tick" : "score"}>{game.scores[player]}</div>
      </div>
      {!game.markerInCenter && game.nextStarter === player ? (
        <p className="quiet">Starts the next round</p>
      ) : null}
      <div className="bench">
      <div className="pattern">
        {Array.from({ length: WALL_SIZE }, (_, row) => {
          const index = player * WALL_SIZE + row;
          const count = game.lineCount[index];
          const color = game.lineColor[index];
          const can = legalDest.has(row);
          return (
            <div className={focus?.aimLine === row ? "line aim" : "line"} key={row}>
              <button
                type="button"
                className={can ? "row legal" : "row"}
                disabled={!can}
                onClick={() => onDest(row)}
                aria-label={can ? `Place on row ${row + 1}` : `Row ${row + 1}`}
              >
                <span className="row-slots">
                  {Array.from({ length: row + 1 }, (_, slot) => {
                    const filled = slot < count && color >= 0;
                    return filled ? (
                      <TileFace key={slot} color={color as ColorIndex} />
                    ) : (
                      <span key={slot} className="slot" />
                    );
                  })}
                </span>
              </button>
            </div>
          );
        })}
      </div>
      <div className="wall" aria-label="Grid">
        {Array.from({ length: WALL_SIZE * WALL_SIZE }, (_, cell) => {
          const row = Math.floor(cell / WALL_SIZE);
          const col = cell % WALL_SIZE;
          const filled = game.wall[player * 25 + cell] === 1;
          const color = wallColor(row, col);
          const landed = focus?.landed?.row === row && focus.landed.col === col;
          const target = focus?.target?.row === row && focus.target.col === col;
          const inRun = focus?.run.some((spot) => spot.row === row && spot.col === col) ?? false;
          const pop = focus?.pop?.row === row && focus.pop.col === col ? focus.pop.text : null;
          const tone = ["wall-cell", landed ? "landed" : "", target ? "target" : "", inRun ? "run" : ""]
            .filter(Boolean)
            .join(" ");
          return (
            <div className={tone} key={cell}>
              <TileFace color={color} ghost={!filled} />
              {pop ? <span className="tally">{pop}</span> : null}
            </div>
          );
        })}
      </div>
      </div>
      <div className="spill">
        <button
          type="button"
          className={legalDest.has(5) ? "spill-slot legal" : "spill-slot"}
          disabled={!legalDest.has(5)}
          onClick={() => onDest(5)}
          aria-label="Place on the spill"
        >
          <span className="spill-slots">
            {Array.from({ length: 7 }, (_, index) => {
              const slot = index < floorHidden ? undefined : game.floor[player][index];
              const aiming = focus?.aimFloor === index;
              const pop = focus?.floorPop?.index === index ? focus.floorPop.text : null;
              return (
                <span className={aiming ? "floor-cell aim" : "floor-cell"} key={index}>
                  <span className="penalty">−{FLOOR_PENALTY[index]}</span>
                  {slot ? <FloorFace slot={slot} /> : <span className="slot" />}
                  {pop ? <span className="tally minus">{pop}</span> : null}
                </span>
              );
            })}
          </span>
        </button>
        <div className="bonus-legend" aria-label="End of game bonuses">
          <span><b>+2</b> row</span>
          <span><b>+7</b> column</span>
          <span><b>+10</b> color</span>
        </div>
      </div>
    </article>
  );
}

function FloorFace({ slot }: { slot: FloorSlot }) {
  switch (slot.kind) {
    case "tile":
      return <TileFace color={slot.color} />;
    case "marker":
      return <Marker />;
    default: {
      const neverSlot: never = slot;
      return neverSlot;
    }
  }
}

function botChoice(mode: Mode, game: Game, salt: number): number {
  switch (mode) {
    case "hotseat":
      throw new Error("hotseat has no bot");
    case "alpha":
      return chooseAlpha(game, { maxDepth: 8, beam: 12, millis: 700, prior: faiencePolicy(game) }).bestId;
    case "random":
      return chooseRandom(game, new Rng(salt));
    case "greedy":
      return chooseHeuristic(game, new Rng(salt));
    case "search":
      return search(game, { sims: BOT_SIMS, seed: salt }).bestId;
    default: {
      const neverMode: never = mode;
      throw new Error(String(neverMode));
    }
  }
}

function thinkingLine(mode: Mode): string {
  switch (mode) {
    case "alpha":
      return "Alpha Azul v1.1 is choosing";
    case "hotseat":
    case "random":
    case "greedy":
    case "search":
      return "The other seat is choosing";
    default: {
      const neverMode: never = mode;
      return neverMode;
    }
  }
}

function describe(id: number): string {
  const action = decodeAction(id);
  const from = action.source === 5 ? "center" : `dish ${action.source + 1}`;
  const onto = action.dest === 5 ? "spill" : `row ${action.dest + 1}`;
  return `${COLOR_NAME[action.color]} from ${from} to ${onto}`;
}

function seatLabel(player: PlayerId, mode: Mode): string {
  if (mode === "hotseat") return player === 0 ? "Alice" : "Bob";
  if (player === 0) return "You";
  if (mode === "alpha") return "Alpha Azul v1.1";
  return "Other seat";
}

function winnerText(winner: Game["winner"], alice: number, bob: number, mode: Mode): string {
  const first = seatLabel(0, mode);
  const second = seatLabel(1, mode);
  if (winner === 0) return `${first} finishes ahead, ${alice} to ${bob}.`;
  if (winner === 1) return `${second} finishes ahead, ${bob} to ${alice}.`;
  if (winner === "shared") return `Shared finish, ${alice} each.`;
  return "The table is still open.";
}

function statusLine(game: Game, mode: Mode, busy: string | null): string {
  if (busy) return busy;
  if (game.over) return winnerText(game.winner, game.scores[0], game.scores[1], mode);
  return `${seatLabel(game.current, mode)} to draft.`;
}

function total(counts: ArrayLike<number>): number {
  let sum = 0;
  for (let i = 0; i < counts.length; i += 1) sum += counts[i];
  return sum;
}
