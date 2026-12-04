"""How the `ai-council` command picks a mode from its arguments."""

from __future__ import annotations

import pytest

from ai_council.cli import route


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([], ("web", [])),
        (["--no-browser", "--port", "8100"], ("web", ["--no-browser", "--port", "8100"])),
        (["--port=9000"], ("web", ["--port=9000"])),
        (["web", "--port", "9000"], ("web", ["--port", "9000"])),
        (["ask", "Should we?"], ("ask", ["Should we?"])),
        (["Should we hire?", "--rounds", "0"], ("ask", ["Should we hire?", "--rounds", "0"])),
        (["--list-models"], ("ask", ["--list-models"])),
        (["models"], ("models", [])),
        (["eval", "report", "--name", "x"], ("eval", ["report", "--name", "x"])),
        (["--help"], ("help", [])),
    ],
)
def test_arguments_select_the_right_mode(args, expected):
    assert route(args) == expected


def test_terminal_allows_at_most_one_debate_round(capsys):
    from ai_council.cli import ask_main

    with pytest.raises(SystemExit):
        ask_main(["Should we hire?", "--rounds", "2"])
    assert "invalid choice" in capsys.readouterr().err
