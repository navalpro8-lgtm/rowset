import json
import os
import subprocess
import sys

_PROBE = """
import json
from django.conf import settings

print(json.dumps(settings.CACHES["default"]))
"""


def _cache_settings(environment: str) -> dict:
    process_environment = {
        **os.environ,
        "DJANGO_SETTINGS_MODULE": "rowset.settings",
        "DJANGO_READ_DOT_ENV": "0",
        "ENVIRONMENT": environment,
        "DEBUG": "off",
        "SITE_URL": "https://rowset.example",
        "SECRET_KEY": "active-secret-" + "s" * 64,
        "POSTGRES_PASSWORD": "postgres-secret-" + "p" * 48,
        "REDIS_HOST": "redis",
        "REDIS_PORT": "6379",
        "REDIS_PASSWORD": "redis-secret-" + "r" * 48,
        "SECRET_KEY_FALLBACKS": "",
    }
    completed = subprocess.run(
        [sys.executable, "-c", _PROBE],
        env=process_environment,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(completed.stdout.strip().splitlines()[-1])


def test_dev_and_prod_share_one_redis_cache_across_workers():
    for environment in ("dev", "prod"):
        cache = _cache_settings(environment)

        assert cache["BACKEND"] == "django.core.cache.backends.redis.RedisCache"
        assert cache["LOCATION"].startswith("redis://:")
        assert cache["LOCATION"].endswith("@redis:6379/0")
        assert cache["KEY_PREFIX"] == "rowset-cache"


def test_tests_keep_an_in_memory_cache():
    assert _cache_settings("test")["BACKEND"] == ("django.core.cache.backends.locmem.LocMemCache")
