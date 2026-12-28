"""A player is any function that takes a board and returns a legal move."""
import random

import chess


def random_player(board: chess.Board) -> chess.Move:
    return random.choice(list(board.legal_moves))