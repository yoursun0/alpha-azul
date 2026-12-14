import type { SearchMove, SearchResult } from "./search";

export type MoveLabel = "best" | "inaccuracy" | "mistake" | "blunder";

export interface MoveJudgement {
  label: MoveLabel;
  qGap: number;
  played: SearchMove | null;
  best: SearchMove;
}

/**
 * Visit leader is best. Anything else is graded by how far its Q sits
 * below the visit leader. Thresholds are a starting point for this game,
 * not a copy of chess-site bands.
 */
export function judgeMove(result: SearchResult, playedId: number): MoveJudgement {
  if (result.moves.length === 0 || result.bestId < 0) {
    throw new Error("search returned no moves");
  }
  const best = result.moves[0];
  const played = result.moves.find((move) => move.id === playedId) ?? null;
  const maxVisits = best.visits;
  const playedQ = played?.q ?? -1;
  const qGap = best.q - playedQ;
  if (played && played.visits === maxVisits) {
    return { label: "best", qGap: 0, played, best };
  }
  let label: MoveLabel;
  if (qGap < 0.15) label = "inaccuracy";
  else if (qGap < 0.4) label = "mistake";
  else label = "blunder";
  return { label, qGap, played, best };
}
