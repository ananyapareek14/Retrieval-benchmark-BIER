import pytest

from retrieval_bench import __version__
from retrieval_bench.cli import main


def test_version() -> None:
    assert __version__ == "0.1.0"


def test_cli_requires_a_command() -> None:
    with pytest.raises(SystemExit):
        main([])
