"""Step 2: material counting + minimax with alpha-beta. Run: python search.py"""
import random

import chess

from arena import match
from players import random_player

VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
          chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
MATE = 1000


def material(board: chess.Board) -> int:
    """Material score from the point of view of the side to move."""
    score = 0
    for piece in board.piece_map().values():
        value = VALUES[piece.piece_type]
        score += value if piece.color == board.turn else -value
    return score


def negamax(board, depth, alpha, beta, evaluate=None) -> float:
    """Best score the side to move can force, looking `depth` plies ahead."""
    if board.is_checkmate():
        return -MATE - depth  # prefer faster mates
    if (board.is_stalemate() or board.is_insufficient_material()
            or board.can_claim_fifty_moves() or board.is_repetition(3)):
        return 0
    if depth == 0:
        return (evaluate or material)(board)
    for move in board.legal_moves:
        board.push(move)
        score = -negamax(board, depth - 1, -beta, -alpha, evaluate)  # their gain is our loss
        board.pop()
        if score >= beta:
            return beta  # opponent would never allow this line: stop looking
        alpha = max(alpha, score)
    return alpha


def make_minimax(depth=2, evaluate=None):
    def player(board):
        moves = list(board.legal_moves)
        random.shuffle(moves)  # random choice between equally good moves
        best_move, best = None, -float("inf")
        for move in moves:
            board.push(move)
            score = -negamax(board, depth - 1, -float("inf"), -best, evaluate)
            board.pop()
            if score > best:
                best_move, best = move, score
        return best_move

    player.__name__ = f"minimax_d{depth}"
    return player


if __name__ == "__main__":
    random.seed(42)
    # sanity check: the bot must find a mate in one
    test = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
    assert make_minimax(2)(test) == chess.Move.from_uci("a1a8")
    with open("games_minimax.pgn", "w") as f:
        print(match(make_minimax(2), random_player, pgn_file=f))