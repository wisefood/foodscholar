"""Redis client singleton for caching."""
import threading
import logging
import json
from typing import Optional, Any, TYPE_CHECKING

from config import config

logger = logging.getLogger(__name__)

if TYPE_CHECKING:  # pragma: no cover
    import redis as redis_type
else:  # pragma: no cover
    redis_type = Any

try:
    import redis
except Exception as e:  # pragma: no cover
    redis = None
    _REDIS_IMPORT_ERROR = e


class RedisClientSingleton:
    """Thread-safe singleton Redis client."""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    instance = super().__new__(cls)
                    instance._initialize()
                    cls._instance = instance
        return cls._instance

    def _initialize(self):
        """Initialize Redis connection pool."""
        if redis is None:  # pragma: no cover
            raise RuntimeError(
                "redis is required to use RedisClientSingleton. "
                "Install it (and its dependencies) to enable caching features."
            ) from _REDIS_IMPORT_ERROR

        redis_host = config.settings["REDIS_HOST"]
        redis_port = config.settings["REDIS_PORT"]
        connect_timeout = float(config.settings.get("REDIS_CONNECT_TIMEOUT_SECONDS", 2))
        socket_timeout = float(config.settings.get("REDIS_SOCKET_TIMEOUT_SECONDS", 5))
        max_connections = int(config.settings.get("REDIS_MAX_CONNECTIONS", 50))

        # Bounded everywhere: there were no socket timeouts (a half-open
        # connection hung the calling thread), and a non-blocking pool of 10
        # raised ConnectionError on any burst. A BlockingConnectionPool makes
        # a burst wait (up to REDIS_POOL_WAIT_SECONDS) for a free connection.
        self._pool = redis.BlockingConnectionPool(
            host=redis_host,
            port=redis_port,
            db=5,
            decode_responses=True,
            max_connections=max_connections,
            timeout=float(config.settings.get("REDIS_POOL_WAIT_SECONDS", 5)),
            socket_connect_timeout=connect_timeout,
            socket_timeout=socket_timeout,
        )
        self._client = redis.Redis(connection_pool=self._pool)
        # Queue pops (BLPOP) block for up to a worker's poll interval, longer
        # than the per-command timeout above, so they get their own small pool
        # whose read timeout covers the longest poll.
        self._blocking_pool = redis.ConnectionPool(
            host=redis_host,
            port=redis_port,
            db=5,
            decode_responses=True,
            max_connections=10,
            socket_connect_timeout=connect_timeout,
            socket_timeout=max(socket_timeout, self._longest_poll_seconds() + 10),
        )
        self._blocking_client = redis.Redis(connection_pool=self._blocking_pool)
        logger.info(f"Initialized Redis connection pool at {redis_host}:{redis_port}")

    @staticmethod
    def _longest_poll_seconds() -> float:
        keys = (
            "WORKER_POLL_INTERVAL",
            "ENRICHMENT_JOB_POLL_INTERVAL",
            "GUIDELINE_WORKER_POLL_INTERVAL",
            "GUIDELINE_ENRICHMENT_WORKER_POLL_INTERVAL",
            "GUIDE_EXPORT_WORKER_POLL_INTERVAL",
        )
        values = []
        for key in keys:
            try:
                values.append(float(config.settings.get(key) or 0))
            except (TypeError, ValueError):
                continue
        return max(values or [10.0])

    @property
    def client(self) -> "redis_type.Redis":
        """Get Redis client instance."""
        return self._client

    @property
    def blocking_client(self) -> "redis_type.Redis":
        """A client for blocking queue pops (BLPOP), with a long read timeout."""
        return self._blocking_client

    def set(self, key: str, value: Any, ex: Optional[int] = None):
        """
        Set a value in Redis.

        Args:
            key: Redis key
            value: Value to store (will be JSON serialized if dict)
            ex: Expiration time in seconds
        """
        try:
            if isinstance(value, dict):
                value = json.dumps(value)
            self._client.set(key, value, ex=ex)
        except Exception as e:
            logger.error(f"Error setting Redis key {key}: {e}")
            raise

    def setex(self, key: str, time: int, value: Any):
        """
        Set a value with expiration time.

        Args:
            key: Redis key
            time: Expiration time in seconds
            value: Value to store
        """
        try:
            if isinstance(value, dict):
                value = json.dumps(value)
            self._client.setex(key, time, value)
        except Exception as e:
            logger.error(f"Error setting Redis key {key} with expiration: {e}")
            raise

    def get(self, key: str) -> Optional[Any]:
        """
        Get a value from Redis.

        Args:
            key: Redis key

        Returns:
            Value (JSON deserialized if applicable) or None
        """
        try:
            value = self._client.get(key)
            if value is None:
                return None

            try:
                return json.loads(value)
            except (TypeError, json.JSONDecodeError):
                return value
        except Exception as e:
            logger.error(f"Error getting Redis key {key}: {e}")
            return None

    def delete(self, key: str) -> int:
        """
        Delete a key from Redis.

        Args:
            key: Redis key

        Returns:
            Number of keys deleted
        """
        try:
            return self._client.delete(key)
        except Exception as e:
            logger.error(f"Error deleting Redis key {key}: {e}")
            raise

    def keys(self, pattern: str) -> list:
        """
        Get all keys matching a pattern.

        Args:
            pattern: Redis key pattern (e.g., 'search_summary:*')

        Returns:
            List of matching keys
        """
        try:
            return self._client.keys(pattern)
        except Exception as e:
            logger.error(f"Error getting Redis keys with pattern {pattern}: {e}")
            return []

    def exists(self, key: str) -> bool:
        """
        Check if a key exists.

        Args:
            key: Redis key

        Returns:
            True if key exists, False otherwise
        """
        try:
            return bool(self._client.exists(key))
        except Exception as e:
            logger.error(f"Error checking Redis key existence {key}: {e}")
            return False


def blocking_client_of(wrapper: Any) -> Any:
    """The client to run a blocking pop (BLPOP) on.

    The singleton's dedicated blocking client when given the singleton; any
    other object (a test double) keeps using its ``client``.
    """
    if isinstance(wrapper, RedisClientSingleton):
        return wrapper.blocking_client
    return wrapper.client


# Legacy compatibility
class RedisClient:
    """Legacy Redis client for backward compatibility."""

    _pool = None

    @classmethod
    def _initialize_redis(cls):
        if redis is None:  # pragma: no cover
            raise RuntimeError(
                "redis is required to use RedisClient. "
                "Install it (and its dependencies) to enable caching features."
            ) from _REDIS_IMPORT_ERROR

        redis_host = config.settings["REDIS_HOST"]
        redis_port = config.settings["REDIS_PORT"]

        cls._pool = redis.ConnectionPool(
            host=redis_host,
            port=redis_port,
            db=2,
            decode_responses=True,
            max_connections=10,
            socket_connect_timeout=float(
                config.settings.get("REDIS_CONNECT_TIMEOUT_SECONDS", 2)
            ),
            socket_timeout=float(config.settings.get("REDIS_SOCKET_TIMEOUT_SECONDS", 5)),
        )
        logger.info("Initialized Redis connection pool")
        return cls._pool

    def set(self, key, value):
        """Set a value in Redis using a connection from the pool."""
        try:
            if self._pool is None:
                self._initialize_redis()
            conn = redis.Redis(connection_pool=self._pool)
            if isinstance(value, dict):
                conn.set(key, json.dumps(value))
            else:
                conn.set(key, value)
        except Exception as e:
            logger.error(f"Error setting key {key}: {e}")
            raise

    def get(self, key):
        """Get a value from Redis using a connection from the pool."""
        try:
            if self._pool is None:
                self._initialize_redis()
            conn = redis.Redis(connection_pool=self._pool)
            value = conn.get(key)
            try:
                return json.loads(value)
            except (TypeError, json.JSONDecodeError):
                return value
        except Exception as e:
            logger.error(f"Error getting key {key}: {e}")
            raise

    def delete(self, key):
        """Delete a value from Redis using a connection from the pool."""
        try:
            if self._pool is None:
                self._initialize_redis()
            conn = redis.Redis(connection_pool=self._pool)
            conn.delete(key)
        except Exception as e:
            logger.error(f"Error deleting key {key}: {e}")
            raise


# Create legacy singleton instance
REDIS = RedisClient()
