"""Test bootstrap: provide harmless DB settings before application imports.

The application builds DB_CONFIG at import time. Tests mock database access,
so placeholder values are sufficient and no PostgreSQL server is contacted.
"""
import os

os.environ.setdefault("DB_NAME", "saferoute_test")
os.environ.setdefault("DB_USER", "chandu")
os.environ.setdefault("DB_PASSWORD", "Chandu@2003")
os.environ.setdefault("DB_HOST", "127.0.0.1")
os.environ.setdefault("DB_PORT", "5432")
