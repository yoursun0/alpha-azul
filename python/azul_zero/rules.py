"""Rules port. Must match packages/engine and fixtures/contract.json."""

from __future__ import annotations

from typing import Callable

COLOR_COUNT = 5
TILES_PER_COLOR = 20
FACTORY_COUNT = 5
TILES_PER_FACTORY = 4
WALL_SIZE = 5
FLOOR_LIMIT = 7
FLOOR_PENALTY = (1, 1, 2, 2, 2, 3, 3)
ACTION_SPACE = 180
OBS_SIZE = 249
ROLLOUT_ROUND_CAP = 20

FloorSlot = tuple[str, int]


def i32(value: int) -> int:
    value &= 0xFFFFFFFF
    if value >= 0x80000000:
        return value - 0x100000000
    return value


def u32(value: int) -> int:
    return value & 0xFFFFFFFF


def imul(left: int, right: int) -> int:
    return i32(i32(left) * i32(right))


def mulberry_next(state: int) -> tuple[int, int]:
    a = i32(state + 0x6D2B79F5)
    a_u = u32(a)
    t0 = imul(i32(a_u ^ (a_u >> 15)), i32(1 | a))
    t0_u = u32(t0)
    mixed = imul(i32(t0_u ^ (t0_u >> 7)), i32(61 | t0))
    t1 = i32(i32(t0 + mixed) ^ t0)
    t1_u = u32(t1)
    roll = u32(t1_u ^ (t1_u >> 14))
    return u32(a), roll


class Rng:
    def __init__(self, state: int) -> None:
        self.state = state

    def next_u32(self) -> int:
        self.state, roll = mulberry_next(self.state)
        return roll

    def int(self, count: int) -> int:
        return self.next_u32() % count

    def float(self) -> float:
        return self.next_u32() / 4294967296


def wall_column(row: int, color: int) -> int:
    return (color + row) % WALL_SIZE


def wall_color(row: int, col: int) -> int:
    return (col - row) % WALL_SIZE


def decode_action(action_id: int) -> tuple[int, int, int]:
    dest = action_id % 6
    rest = action_id // 6
    color = rest % COLOR_COUNT
    source = rest // COLOR_COUNT
    return source, color, dest


def encode_action(source: int, color: int, dest: int) -> int:
    return (source * COLOR_COUNT + color) * 6 + dest


def recolor_action(action_id: int, perm: list[int]) -> int:
    source, color, dest = decode_action(action_id)
    return encode_action(source, perm[color], dest)


def recolor_policy(policy: list[float], perm: list[int]) -> list[float]:
    moved = [0.0] * ACTION_SPACE
    for action_id, probability in enumerate(policy):
        if probability == 0:
            continue
        moved[recolor_action(action_id, perm)] += probability
    return moved


def side_result(winner: int | str | None, player: int) -> float:
    if winner == player:
        return 1.0
    if winner == "shared" or winner is None:
        return 0.0
    return -1.0


def _permute_vector(counts: list[int], perm: list[int]) -> list[int]:
    moved = [0] * len(counts)
    for color, count in enumerate(counts):
        moved[perm[color]] = count
    return moved


def _permute_groups(counts: list[int], groups: int, perm: list[int]) -> list[int]:
    moved = [0] * len(counts)
    for group in range(groups):
        base = group * COLOR_COUNT
        for color in range(COLOR_COUNT):
            moved[base + perm[color]] = counts[base + color]
    return moved


def _permute_floor(slots: list[FloorSlot], perm: list[int]) -> list[FloorSlot]:
    moved: list[FloorSlot] = []
    for kind, color in slots:
        if kind == "t":
            moved.append(("t", perm[color]))
        elif kind == "m":
            moved.append(("m", 0))
        else:
            raise RuntimeError(f"unknown floor slot {kind}")
    return moved


def floor_penalty(occupants: int) -> int:
    total = 0
    for index in range(min(occupants, FLOOR_LIMIT)):
        total += FLOOR_PENALTY[index]
    return total


def placement_points(wall: list[int], player: int, row: int, col: int) -> int:
    base = player * 25

    def filled(r: int, c: int) -> bool:
        return wall[base + r * 5 + c] == 1

    horizontal = 1
    c = col - 1
    while c >= 0 and filled(row, c):
        horizontal += 1
        c -= 1
    c = col + 1
    while c < WALL_SIZE and filled(row, c):
        horizontal += 1
        c += 1
    vertical = 1
    r = row - 1
    while r >= 0 and filled(r, col):
        vertical += 1
        r -= 1
    r = row + 1
    while r < WALL_SIZE and filled(r, col):
        vertical += 1
        r += 1
    if horizontal == 1 and vertical == 1:
        return 1
    score = 0
    if horizontal > 1:
        score += horizontal
    if vertical > 1:
        score += vertical
    return score


def other(player: int) -> int:
    return 1 - player


class Game:
    def __init__(self) -> None:
        self.factories = [0] * (FACTORY_COUNT * COLOR_COUNT)
        self.center = [0] * COLOR_COUNT
        self.marker_in_center = True
        self.line_color = [-1] * (2 * WALL_SIZE)
        self.line_count = [0] * (2 * WALL_SIZE)
        self.wall = [0] * (2 * 25)
        self.floor: list[list[FloorSlot]] = [[], []]
        self.scores = [0, 0]
        self.bag = [0] * COLOR_COUNT
        self.lid = [0] * COLOR_COUNT
        self.current = 0
        self.next_starter = 0
        self.round = 1
        self.over = False
        self.winner: int | str | None = None
        self.rng = 1

    @staticmethod
    def create(seed: int) -> Game:
        game = Game()
        game.rng = seed & 0xFFFFFFFF
        game.bag = [TILES_PER_COLOR] * COLOR_COUNT
        game.refill_factories()
        return game

    def clone(self) -> Game:
        copy = Game()
        copy.factories = self.factories.copy()
        copy.center = self.center.copy()
        copy.marker_in_center = self.marker_in_center
        copy.line_color = self.line_color.copy()
        copy.line_count = self.line_count.copy()
        copy.wall = self.wall.copy()
        copy.floor = [self.floor[0].copy(), self.floor[1].copy()]
        copy.scores = self.scores.copy()
        copy.bag = self.bag.copy()
        copy.lid = self.lid.copy()
        copy.current = self.current
        copy.next_starter = self.next_starter
        copy.round = self.round
        copy.over = self.over
        copy.winner = self.winner
        copy.rng = self.rng
        return copy

    def recolor(self, perm: list[int]) -> Game:
        """Relabel glaze colors. The wall pattern moves with the color."""
        copy = self.clone()
        copy.factories = _permute_groups(self.factories, FACTORY_COUNT, perm)
        copy.center = _permute_vector(self.center, perm)
        copy.bag = _permute_vector(self.bag, perm)
        copy.lid = _permute_vector(self.lid, perm)
        copy.line_color = [perm[color] if color >= 0 else -1 for color in self.line_color]
        moved = [0] * len(self.wall)
        for player in (0, 1):
            for row in range(WALL_SIZE):
                for col in range(WALL_SIZE):
                    if self.wall[player * 25 + row * 5 + col] == 0:
                        continue
                    color = wall_color(row, col)
                    moved[player * 25 + row * 5 + wall_column(row, perm[color])] = 1
        copy.wall = moved
        copy.floor = [_permute_floor(slots, perm) for slots in self.floor]
        return copy

    def tile_count(self) -> int:
        tiles = sum(self.factories) + sum(self.center) + sum(self.bag) + sum(self.lid)
        tiles += sum(self.line_count) + sum(self.wall)
        for player in (0, 1):
            for slot in self.floor[player]:
                if slot[0] == "t":
                    tiles += 1
        return tiles

    def source_count(self, source: int, color: int) -> int:
        if source < FACTORY_COUNT:
            return self.factories[source * COLOR_COUNT + color]
        return self.center[color]

    def can_place(self, player: int, row: int, color: int) -> bool:
        index = player * WALL_SIZE + row
        existing = self.line_color[index]
        if self.line_count[index] >= row + 1:
            return False
        if existing != -1 and existing != color:
            return False
        col = wall_column(row, color)
        return self.wall[player * 25 + row * 5 + col] == 0

    def legal_action_ids(self) -> list[int]:
        if self.over:
            return []
        ids: list[int] = []
        for source in range(FACTORY_COUNT + 1):
            for color in range(COLOR_COUNT):
                if self.source_count(source, color) == 0:
                    continue
                for row in range(WALL_SIZE):
                    if self.can_place(self.current, row, color):
                        ids.append((source * COLOR_COUNT + color) * 6 + row)
                ids.append((source * COLOR_COUNT + color) * 6 + 5)
        return ids

    def apply(self, action_id: int) -> None:
        if self.over:
            raise RuntimeError("game is over")
        source, color, dest = decode_action(action_id)
        player = self.current
        taken = self._take(source, color)
        if taken <= 0:
            raise RuntimeError(f"illegal action {action_id}")
        if source == FACTORY_COUNT and self.marker_in_center:
            self.marker_in_center = False
            self.next_starter = player
            self._place_floor(player, ("m", 0))
        self._give(player, dest, color, taken)
        if self._offers_empty():
            self._wall_phase()
            if self._has_complete_row():
                self._bonuses()
                self.over = True
                self.winner = self._winner()
                return
            self._prepare()
            return
        self.current = other(player)

    def force_end(self) -> None:
        if self.over:
            return
        self._bonuses()
        self.over = True
        self.winner = self._winner()

    def return_offers_to_bag(self) -> None:
        for index, count in enumerate(self.factories):
            self.bag[index % COLOR_COUNT] += count
            self.factories[index] = 0
        for color in range(COLOR_COUNT):
            self.bag[color] += self.center[color]
            self.center[color] = 0

    def set_bag_and_lid(self, bag: list[int], lid: list[int]) -> None:
        self.bag = list(bag)
        self.lid = list(lid)

    def refill_factories(self) -> None:
        for factory in range(FACTORY_COUNT):
            for _slot in range(TILES_PER_FACTORY):
                color = self._draw()
                if color is None:
                    return
                self.factories[factory * COLOR_COUNT + color] += 1

    def complete_rows(self, player: int) -> int:
        return sum(1 for row in range(WALL_SIZE) if self._row_filled(player, row))

    def _take(self, source: int, color: int) -> int:
        if source < FACTORY_COUNT:
            index = source * COLOR_COUNT + color
            taken = self.factories[index]
            self.factories[index] = 0
            for other_color in range(COLOR_COUNT):
                slot = source * COLOR_COUNT + other_color
                if self.factories[slot] == 0:
                    continue
                self.center[other_color] += self.factories[slot]
                self.factories[slot] = 0
            return taken
        taken = self.center[color]
        self.center[color] = 0
        return taken

    def _give(self, player: int, dest: int, color: int, taken: int) -> None:
        if dest == 5:
            self._overflow(player, color, taken)
            return
        index = player * WALL_SIZE + dest
        space = dest + 1 - self.line_count[index]
        place = min(space, taken)
        if place > 0 and self.line_color[index] == -1:
            self.line_color[index] = color
        self.line_count[index] += place
        self._overflow(player, color, taken - place)

    def _overflow(self, player: int, color: int, count: int) -> None:
        for _ in range(count):
            if not self._place_floor(player, ("t", color)):
                self.lid[color] += 1

    def _place_floor(self, player: int, slot: FloorSlot) -> bool:
        floor = self.floor[player]
        if len(floor) >= FLOOR_LIMIT:
            return False
        floor.append(slot)
        return True

    def _offers_empty(self) -> bool:
        return all(count == 0 for count in self.factories) and all(count == 0 for count in self.center)

    def _wall_phase(self) -> None:
        for player in (0, 1):
            for row in range(WALL_SIZE):
                index = player * WALL_SIZE + row
                capacity = row + 1
                if self.line_count[index] != capacity or self.line_color[index] == -1:
                    continue
                color = self.line_color[index]
                col = wall_column(row, color)
                cell = player * 25 + row * 5 + col
                self.wall[cell] = 1
                self.scores[player] += placement_points(self.wall, player, row, col)
                self.lid[color] += capacity - 1
                self.line_count[index] = 0
                self.line_color[index] = -1
            penalty = floor_penalty(len(self.floor[player]))
            self.scores[player] = max(0, self.scores[player] - penalty)
            for slot in self.floor[player]:
                if slot[0] == "t":
                    self.lid[slot[1]] += 1
            self.floor[player] = []

    def _has_complete_row(self) -> bool:
        return self.complete_rows(0) > 0 or self.complete_rows(1) > 0

    def _row_filled(self, player: int, row: int) -> bool:
        base = player * 25 + row * 5
        return all(self.wall[base + col] == 1 for col in range(WALL_SIZE))

    def _bonuses(self) -> None:
        for player in (0, 1):
            columns = 0
            for col in range(WALL_SIZE):
                if all(self.wall[player * 25 + row * 5 + col] == 1 for row in range(WALL_SIZE)):
                    columns += 1
            colors = 0
            for color in range(COLOR_COUNT):
                if all(
                    self.wall[player * 25 + row * 5 + wall_column(row, color)] == 1
                    for row in range(WALL_SIZE)
                ):
                    colors += 1
            self.scores[player] += self.complete_rows(player) * 2 + columns * 7 + colors * 10

    def _winner(self) -> int | str:
        if self.scores[0] != self.scores[1]:
            return 0 if self.scores[0] > self.scores[1] else 1
        rows0 = self.complete_rows(0)
        rows1 = self.complete_rows(1)
        if rows0 != rows1:
            return 0 if rows0 > rows1 else 1
        return "shared"

    def _prepare(self) -> None:
        self.marker_in_center = True
        self.current = self.next_starter
        self.next_starter = self.current
        self.round += 1
        self.refill_factories()

    def _draw(self) -> int | None:
        if sum(self.bag) == 0:
            if sum(self.lid) == 0:
                return None
            self.bag = self.lid.copy()
            self.lid = [0] * COLOR_COUNT
        total = sum(self.bag)
        state, roll = mulberry_next(self.rng)
        self.rng = state
        pick = roll % total
        for color in range(COLOR_COUNT):
            if pick < self.bag[color]:
                self.bag[color] -= 1
                return color
            pick -= self.bag[color]
        return None


def outcome(game: Game, perspective: int) -> float:
    judged = game if game.over else _ended(game)
    mine = judged.scores[perspective]
    opp = judged.scores[other(perspective)]
    margin = max(-1.0, min(1.0, (mine - opp) / 50))
    win = 0.0
    if judged.winner == perspective:
        win = 1.0
    elif judged.winner == other(perspective):
        win = -1.0
    return 0.5 * win + 0.5 * margin


def _ended(game: Game) -> Game:
    copy = game.clone()
    copy.force_end()
    return copy


def encode_observation(game: Game, perspective: int | None = None) -> list[float]:
    if perspective is None:
        perspective = game.current
    features: list[float] = []

    def write(value: float) -> None:
        features.append(value)

    for factory in range(FACTORY_COUNT):
        for color in range(COLOR_COUNT):
            write(game.factories[factory * COLOR_COUNT + color] / TILES_PER_FACTORY)
    for color in range(COLOR_COUNT):
        write(game.center[color] / TILES_PER_COLOR)
    write(1.0 if game.marker_in_center else 0.0)
    _write_player(game, perspective, write)
    _write_player(game, other(perspective), write)
    write(1.0 if game.next_starter == perspective else 0.0)
    write(game.round / 10)
    for color in range(COLOR_COUNT):
        write(game.bag[color] / TILES_PER_COLOR)
    for color in range(COLOR_COUNT):
        write(game.lid[color] / TILES_PER_COLOR)
    if len(features) != OBS_SIZE:
        raise RuntimeError(f"observation width {len(features)} != {OBS_SIZE}")
    return features


def _write_player(game: Game, player: int, write: Callable[[float], None]) -> None:
    for row in range(WALL_SIZE):
        line = player * WALL_SIZE + row
        color = game.line_color[line]
        for candidate in range(COLOR_COUNT):
            write(1.0 if color == candidate else 0.0)
        write(game.line_count[line] / (row + 1))
    for cell in range(WALL_SIZE * WALL_SIZE):
        write(float(game.wall[player * 25 + cell]))
    row_fill = [0] * WALL_SIZE
    col_fill = [0] * WALL_SIZE
    color_fill = [0] * COLOR_COUNT
    for row in range(WALL_SIZE):
        for col in range(WALL_SIZE):
            if game.wall[player * 25 + row * 5 + col] == 0:
                continue
            row_fill[row] += 1
            col_fill[col] += 1
            color_fill[(col - row) % WALL_SIZE] += 1
    for count in row_fill:
        write(count / WALL_SIZE)
    for count in col_fill:
        write(count / WALL_SIZE)
    for count in color_fill:
        write(count / WALL_SIZE)
    for color in range(COLOR_COUNT):
        missing = -1
        for row in range(WALL_SIZE):
            col = wall_column(row, color)
            if game.wall[player * 25 + row * 5 + col] == 0:
                missing = row
                break
        for row in range(WALL_SIZE):
            write(1.0 if missing == row else 0.0)
    floor_colors = [0] * COLOR_COUNT
    marker = 0.0
    for slot in game.floor[player]:
        if slot[0] == "t":
            floor_colors[slot[1]] += 1
        elif slot[0] == "m":
            marker = 1.0
        else:
            raise RuntimeError(f"unknown floor slot {slot[0]}")
    for count in floor_colors:
        write(count / 7)
    write(marker)
    write(len(game.floor[player]) / 7)
    write(game.scores[player] / 100)


def choose_random(game: Game, rng: Rng) -> int:
    ids = game.legal_action_ids()
    return ids[rng.int(len(ids))]


def choose_heuristic(game: Game, rng: Rng) -> int:
    ids = game.legal_action_ids()
    best = float("-inf")
    tied: list[int] = []
    for action_id in ids:
        score = _score_action(game, action_id)
        if score > best + 1e-6:
            best = score
            tied = [action_id]
        elif abs(score - best) <= 1e-6:
            tied.append(action_id)
    return tied[rng.int(len(tied))]


def _score_action(game: Game, action_id: int) -> float:
    source, color, dest = decode_action(action_id)
    player = game.current
    taken = game.source_count(source, color)
    score = 0.0
    if source == FACTORY_COUNT and game.marker_in_center:
        score -= 2
    if dest == 5:
        occupants = len(game.floor[player]) + (1 if source == FACTORY_COUNT and game.marker_in_center else 0)
        score -= floor_penalty(occupants + taken) - floor_penalty(occupants)
        score -= taken * 0.5
        return score
    row = dest
    have = game.line_count[player * WALL_SIZE + row]
    space = row + 1 - have
    place = min(space, taken)
    overflow = taken - place
    score += place * 2
    score += ((have + place) / (row + 1)) * 1.5
    if have + place == row + 1:
        score += 6
        score += _estimate_placement(game, row, color)
        if game.round >= 4:
            score += _finish_bonus(game, row, color)
    if overflow > 0:
        marker = 1 if source == FACTORY_COUNT and game.marker_in_center else 0
        occupants = len(game.floor[player]) + marker
        score -= (floor_penalty(occupants + overflow) - floor_penalty(occupants)) * 2
    return score


def _estimate_placement(game: Game, row: int, color: int) -> int:
    player = game.current
    col = wall_column(row, color)
    wall = game.wall
    base = player * 25

    def filled(r: int, c: int) -> bool:
        return (r == row and c == col) or wall[base + r * 5 + c] == 1

    horizontal = 1
    c = col - 1
    while c >= 0 and filled(row, c):
        horizontal += 1
        c -= 1
    c = col + 1
    while c < WALL_SIZE and filled(row, c):
        horizontal += 1
        c += 1
    vertical = 1
    r = row - 1
    while r >= 0 and filled(r, col):
        vertical += 1
        r -= 1
    r = row + 1
    while r < WALL_SIZE and filled(r, col):
        vertical += 1
        r += 1
    if horizontal == 1 and vertical == 1:
        return 1
    points = 0
    if horizontal > 1:
        points += horizontal
    if vertical > 1:
        points += vertical
    return points


def _finish_bonus(game: Game, row: int, color: int) -> int:
    player = game.current
    col = wall_column(row, color)
    row_count = sum(
        1
        for c in range(WALL_SIZE)
        if c != col and game.wall[player * 25 + row * 5 + c] == 1
    )
    col_count = sum(
        1
        for r in range(WALL_SIZE)
        if r != row and game.wall[player * 25 + r * 5 + col] == 1
    )
    bonus = 0
    if row_count == WALL_SIZE - 1:
        bonus += 8
    if col_count == WALL_SIZE - 1:
        bonus += 6
    color_count = sum(
        1
        for r in range(WALL_SIZE)
        if game.wall[player * 25 + r * 5 + wall_column(r, color)] == 1
    )
    if color_count == COLOR_COUNT - 1:
        bonus += 5
    return bonus
