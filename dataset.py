"""Step 3b: build train/val/test sets from a Lichess .pgn.zst file.
Run: python dataset.py lichess_db_standard_rated_2013-01.pgn.zst
"""
import io
import random
import sys

import chess
import chess.pgn
import numpy as np
import zstandard

from encode import encode

LABELS = {"1-0": 1.0, "1/2-1/2": 0.5, "0-1": 0.0}


def keep(headers) -> bool:
    try:
        strong = min(int(headers["WhiteElo"]), int(headers["BlackElo"])) >= 1800
    except (KeyError, ValueError):
        return False
    return (strong and headers.get("Result") in LABELS
            and headers.get("Termination") == "Normal"
            and "Bullet" not in headers.get("Event", ""))


def positions(game, n=10, skip=10):
    """Pick up to n random positions, ignoring the first `skip` half-moves."""
    board = game.board()
    seen = []
    for move in game.mainline_moves():
        board.push(move)
        if board.ply() > skip and not board.is_game_over():
            seen.append(encode(board).astype(np.uint8))
    return random.sample(seen, min(n, len(seen)))


def build(path, max_games=10000):
    games = []  # one (positions, label) entry per game
    with open(path, "rb") as raw:
        stream = zstandard.ZstdDecompressor().stream_reader(raw)
        text = io.TextIOWrapper(stream, encoding="utf-8")
        while len(games) < max_games:
            game = chess.pgn.read_game(text)
            if game is None:
                break
            if keep(game.headers):
                sample = positions(game)
                if sample:
                    games.append((sample, LABELS[game.headers["Result"]]))
    return games


def save(games, name):
    assert games, f"no games for {name}"
    x = np.stack([p for sample, _ in games for p in sample])
    y = np.array([label for sample, label in games for _ in sample], dtype=np.float32)
    np.savez_compressed(f"{name}.npz", x=x, y=y)
    print(name, "games:", len(games), "positions:", len(y), "mean label:", round(float(y.mean()), 3))


if __name__ == "__main__":
    random.seed(42)
    games = []
    for path in sys.argv[1:]:
        games += build(path, max_games=30000 - len(games))
    random.shuffle(games)  # split by GAME, never by position
    a, b = int(0.8 * len(games)), int(0.9 * len(games))
    save(games[:a], "train")
    save(games[a:b], "val")
    save(games[b:], "test")