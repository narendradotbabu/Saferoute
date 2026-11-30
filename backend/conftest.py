
"""
Root pytest bootstrap.

Ensures root-level functional tests use the isolated
SafeRoute test database instead of the development database.
"""

import os
import pytest
from dotenv import load_dotenv

# Load .env before application modules import db.py.
load_dotenv()

# Dedicated test database configuration.
test_db_name = os.getenv(
    "SAFEROUTE_TEST_DB_NAME",
    "saferoute_test"
)

# Safety guard: never allow functional tests to target
# an ordinary development or production database.
normalized_name = test_db_name.lower()

if not (
    normalized_name.endswith("_test")
    or normalized_name.startswith("test_")
):
    raise RuntimeError(
        f"Unsafe test database name: {test_db_name}"
    )

# Map test-specific settings to the application's DB_CONFIG.
os.environ["DB_NAME"] = test_db_name

test_user = (
    os.getenv("SAFEROUTE_TEST_DB_USER")
    or os.getenv("DB_USER")
)

test_password = (
    os.getenv("SAFEROUTE_TEST_DB_PASSWORD")
    or os.getenv("DB_PASSWORD")
)

if test_user:
    os.environ["DB_USER"] = test_user

if test_password:
    os.environ["DB_PASSWORD"] = test_password

os.environ["DB_HOST"] = (
    os.getenv("SAFEROUTE_TEST_DB_HOST")
    or os.getenv("DB_HOST", "127.0.0.1")
)

os.environ["DB_PORT"] = (
    os.getenv("SAFEROUTE_TEST_DB_PORT")
    or os.getenv("DB_PORT", "5432")
)
