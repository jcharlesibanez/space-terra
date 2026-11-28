"""space-terra: an interstellar civilization simulator driven by local LLMs."""


def main() -> None:
    from .cli import main as cli_main

    cli_main()
