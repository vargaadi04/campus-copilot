import argparse
import os
from pathlib import Path
from secrets import token_urlsafe


def main() -> None:
    parser = argparse.ArgumentParser(description="Create local environment credentials")
    parser.add_argument("--native-macos", action="store_true")
    parser.add_argument("--output", type=Path, default=Path(".env"))
    args = parser.parse_args()
    password = token_urlsafe(34)
    lines = [f"POSTGRES_PASSWORD={password}", f"CAMPUS_JWT_SECRET={token_urlsafe(48)}"]
    if args.native_macos:
        lines.extend(
            [
                f"CAMPUS_DB_URL=postgresql+psycopg://campus:{password}@127.0.0.1:55439/campus",
                "CAMPUS_REDIS_URL=redis://127.0.0.1:56379/0",
                "CAMPUS_QDRANT_URL=http://127.0.0.1:56333",
                "CAMPUS_OLLAMA_URL=http://127.0.0.1:51434",
            ]
        )
    try:
        fd = os.open(args.output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        parser.exit(1, f"{args.output} already exists. Choose a new output file.\n")
    with os.fdopen(fd, "w", encoding="utf-8") as output:
        output.write("\n".join(lines) + "\n")
    print(f"Created {args.output} with owner-only permissions.")


if __name__ == "__main__":
    main()
