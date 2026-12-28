"""Step 3a: turn a board into numbers. Run: python encode.py"""
import chess
import numpy as np


def encode(board: chess.Board) -> np.ndarray:
    """Return 17 grids of 8x8: 12 for pieces, 1 for turn, 4 for castling."""
    planes = np.zeros((17, 8, 8), dtype=np.float32)
    for square, piece in board.piece_map().items():
        # 0-5 are White's pawn..king, 6-11 are Black's
        index = piece.piece_type - 1 + (0 if piece.color == chess.WHITE else 6)
        planes[index, chess.square_rank(square), chess.square_file(square)] = 1
    if board.turn == chess.WHITE:
        planes[12] = 1
    for i, color in enumerate([chess.WHITE, chess.BLACK]):
        planes[13 + 2 * i] = board.has_kingside_castling_rights(color)
        planes[14 + 2 * i] = board.has_queenside_castling_rights(color)
    return planes


if __name__ == "__main__":
    x = encode(chess.Board())
    assert x.shape == (17, 8, 8)
    assert x[0].sum() == 8       # white pawns
    assert x[:12].sum() == 32    # all pieces
    print("white pawn grid (top row is rank 1):")
    print(x[0].astype(int))