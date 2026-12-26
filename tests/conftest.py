"""
pytest configuration and shared fixtures.
"""

import pytest


@pytest.fixture(scope="session")
def app():
    """Create a Flask test application with an in-memory database."""
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

    from app import app as flask_app
    flask_app.config.update(
        TESTING=True,
        SECRET_KEY="test-secret",
        WTF_CSRF_ENABLED=False,
    )
    from database.database import init_db
    try:
        init_db(flask_app)
    except RuntimeError:
        # The Flask app was already initialised with this SQLAlchemy
        # instance at import time (module-level init_db in app.py).
        # Re-registering raises; the existing registration is exactly
        # what the tests should exercise.
        pass
    return flask_app


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def authenticated_client(client):
    """Return a client that has already signed in as admin."""
    client.post("/login", data={"username": "admin", "password": "admin123"})
    return client
