from pathlib import Path

from .connection import connect

MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "migrations"


def migrate(database_url: str | None = None) -> list[str]:
    applied: list[str] = []
    with connect(database_url) as conn:
        for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
            conn.execute(path.read_text())
            applied.append(path.name)
        conn.commit()
    return applied


def main() -> None:
    for name in migrate():
        print(f"applied {name}")


if __name__ == "__main__":
    main()
