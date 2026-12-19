import os
import shutil
import tempfile

import pytest

# One data folder per test run. /tmp is in RAM on some laptops, so it is deleted when the run ends.
DATA_DIR = tempfile.mkdtemp(prefix="server-test-")
os.environ["SERVER_DATA_DIR"] = DATA_DIR
os.environ.setdefault("JOB_WORKERS", "2")


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    from app.main import app
    with TestClient(app) as c:
        yield c


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(DATA_DIR, ignore_errors=True)
