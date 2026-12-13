"""Allow running EVIDENTIA via `python -m evidentia` (Windows-friendly & Application Control safe)."""

from evidentia.cli.app import app

if __name__ == "__main__":
    app()
