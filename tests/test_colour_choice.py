import chess

from nemesis.learn import record_game
from nemesis.store import Store
from nemesis.web.app import side_for


def test_fixed_colours(tmp_path):
    store = Store(tmp_path / "c.db")
    assert side_for(store, "me", "white") == chess.WHITE
    assert side_for(store, "me", "black") == chess.BLACK


def test_random_gives_both(tmp_path):
    store = Store(tmp_path / "c.db")
    assert {side_for(store, "me", "random") for _ in range(60)} == {chess.WHITE, chess.BLACK}


def test_alternate_swaps_from_the_last_game_against_nemesis(tmp_path):
    store = Store(tmp_path / "c.db")
    assert side_for(store, "me", "alternate") == chess.WHITE          # no games yet: white
    record_game(store, "me", chess.WHITE, ["e2e4", "e7e5"], result="1-0")
    assert side_for(store, "me", "alternate") == chess.BLACK
    record_game(store, "me", chess.BLACK, ["d2d4", "d7d5"], result="0-1")
    assert side_for(store, "me", "alternate") == chess.WHITE
    assert side_for(store, "someone-else", "alternate") == chess.WHITE  # per player
