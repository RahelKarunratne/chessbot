"""Pit two players against each other. Run: python arena.py"""
import random

import chess
import chess.pgn

from players import random_player


def play_game(white, black, max_plies=600, pgn_file=None) -> float:
    """Return White's score: 1 win, 0.5 draw, 0 loss."""
    board = chess.Board()
    while not board.is_game_over(claim_draw=True) and board.ply() < max_plies:
        move = white(board) if board.turn == chess.WHITE else black(board)
        assert move in board.legal_moves, f"illegal move: {move}"
        board.push(move)
    result = board.result(claim_draw=True)
    outcome = board.outcome(claim_draw=True)
    reason = outcome.termination.name if outcome else "MOVE_LIMIT"
    if pgn_file:
        game = chess.pgn.Game.from_board(board)
        game.headers["White"] = white.__name__
        game.headers["Black"] = black.__name__
        game.headers["Result"] = result
        game.headers["Termination"] = reason
        print(game, file=pgn_file, end="\n\n")
    # "*" means we hit the move limit: count it as a draw
    return {"1-0": 1.0, "0-1": 0.0}.get(result, 0.5)


def match(player_a, player_b, games=100, pgn_file=None) -> dict:
    """Play several games, swapping colours each time. Results are for player A."""
    tally = {"wins": 0, "draws": 0, "losses": 0}
    for i in range(games):
        if i % 2 == 0:
            score = play_game(player_a, player_b, pgn_file=pgn_file)
        else:
            score = 1 - play_game(player_b, player_a, pgn_file=pgn_file)
        key = {1.0: "wins", 0.5: "draws", 0.0: "losses"}[score]
        tally[key] += 1
    tally["score"] = (tally["wins"] + 0.5 * tally["draws"]) / games
    return tally


if __name__ == "__main__":
    random.seed(42)
    with open("games.pgn", "w") as f:
        results = match(random_player, random_player, pgn_file=f)
    assert results["wins"] + results["draws"] + results["losses"] == 100
    print(results)