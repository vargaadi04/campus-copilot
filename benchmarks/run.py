import sys

from campus_copilot.cli import main

if __name__ == "__main__":
    sys.argv.insert(1, "evaluate")
    main()
