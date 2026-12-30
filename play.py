"""Network bot vs material bot. Run: python play.py"""
import random

import chess
import torch

from arena import match
from encode import encode
from search import make_minimax
from train_cnn import ChessCNN

model = ChessCNN()
model.load_state_dict(torch.load("cnn_net.pt"))
model.eval()


def network_eval(board: chess.Board) -> float:
    """Score for the side to move: above 0 is good, 0 is even."""
    with torch.no_grad():
        white = model(torch.from_numpy(encode(board)).unsqueeze(0)).item()
    return (white if board.turn == chess.WHITE else 1 - white) - 0.5


if __name__ == "__main__":
    random.seed(42)
    network_bot = make_minimax(2, evaluate=network_eval)
    network_bot.__name__ = "network_d2"
    with open("games_network.pgn", "w") as f:
        print(match(network_bot, make_minimax(2), games=100, pgn_file=f))