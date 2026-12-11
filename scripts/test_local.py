import os
import sys

from sqlalchemy.engine import make_url

from campus_copilot.core.config import Settings

if __name__ == "__main__":
    settings = Settings()
    url = make_url(settings.db_url.get_secret_value())
    if url.host not in ("127.0.0.1", "localhost") or url.port != 55439 or url.database != "campus":
        raise SystemExit("Local tests require the isolated native campus database on port 55439")
    os.environ["CAMPUS_TEST_DB_URL"] = url.set(database="campus_test").render_as_string(
        hide_password=False
    )
    os.execv(sys.executable, [sys.executable, "-m", "pytest", *sys.argv[1:]])  # noqa: S606
