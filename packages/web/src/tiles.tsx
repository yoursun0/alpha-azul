import type { ColorIndex } from "@kiln/engine";
import black from "../../../assets/tile-black.png";
import blue from "../../../assets/tile-blue.png";
import markerArt from "../../../assets/marker.png";
import red from "../../../assets/tile-red.png";
import white from "../../../assets/tile-white.png";
import yellow from "../../../assets/tile-yellow.png";

export const COLOR_NAME = ["blue", "yellow", "red", "black", "white"] as const;

const TILE_ART = [blue, yellow, red, black, white] as const;

export function TileFace({ color, ghost = false, thumb = false }: { color: ColorIndex; ghost?: boolean; thumb?: boolean }) {
  const className = ["tile", ghost ? "ghost" : "", thumb ? "thumb" : ""].filter(Boolean).join(" ");
  return <img className={className} src={TILE_ART[color]} alt={thumb ? COLOR_NAME[color] : ""} draggable={false} />;
}

export function Marker() {
  return <img className="marker" src={markerArt} alt="" title="Starts the next round" draggable={false} />;
}
