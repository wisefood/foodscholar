"""Groq connection pool for efficient ChatGroq instance management."""
import os
import logging
from typing import Optional, Dict, Any, TYPE_CHECKING
from threading import Lock

from backend.model_profiles import apply_profile
from config import config

if TYPE_CHECKING:  # pragma: no cover
    from langchain_groq import ChatGroq as ChatGroqType
else:  # pragma: no cover
    ChatGroqType = Any

try:
    from langchain_groq import ChatGroq
except Exception as e:  # pragma: no cover
    ChatGroq = None
    _LANGCHAIN_GROQ_IMPORT_ERROR = e

logger = logging.getLogger(__name__)


def _current_identity() -> Dict[str, Optional[str]]:
    """Who a model call belongs to, resolved when the call ends.

    A callable rather than a captured value: the usage handler is built once
    per pooled client and then serves every request, so an identity read at
    construction would file every call under whoever warmed the pool.
    """
    try:
        import obs_context

        return {"user_id": obs_context.get_user_sub()}
    except Exception:  # pragma: no cover - defensive
        return {}


class GroqConnectionPool:
    """
    Connection pool for ChatGroq instances.

    Maintains reusable ChatGroq instances keyed by configuration
    to avoid instantiating new connections for every request.
    """

    def __init__(self):
        """Initialize the connection pool."""
        self._pool: Dict[str, ChatGroqType] = {}
        self._lock = Lock()
        self._api_key = os.getenv("GROQ_API_KEY")

        if not self._api_key:
            logger.warning("GROQ_API_KEY not found in environment variables")

    def _get_pool_key(
        self,
        model: str,
        temperature: float,
        **kwargs
    ) -> str:
        """
        Generate a unique key for the pool based on configuration.

        Args:
            model: Model name
            temperature: Model temperature
            **kwargs: Additional configuration parameters

        Returns:
            Unique string key for this configuration
        """
        # Sort kwargs for consistent key generation
        sorted_kwargs = sorted(kwargs.items())
        kwargs_str = "_".join(f"{k}={v}" for k, v in sorted_kwargs)

        key = f"{model}_{temperature}"
        if kwargs_str:
            key += f"_{kwargs_str}"

        return key

    def get_client(
        self,
        model: Optional[str] = None,
        temperature: float = 0.7,
        api_key: Optional[str] = None,
        **kwargs
    ) -> ChatGroqType:
        """
        Get or create a ChatGroq client from the pool.

        Args:
            model: Groq model id; defaults to QA_DEFAULT_MODEL
            temperature: Model temperature (default: 0.7)
            api_key: Optional API key override
            **kwargs: Additional ChatGroq configuration parameters

        Returns:
            ChatGroq instance from the pool
        """
        if ChatGroq is None:  # pragma: no cover
            raise RuntimeError(
                "langchain_groq is required to create a Groq client. "
                "Install it (and its dependencies) to enable LLM features."
            ) from _LANGCHAIN_GROQ_IMPORT_ERROR

        # Use provided API key or fall back to environment variable
        used_api_key = api_key or self._api_key

        model = model or config.settings["QA_DEFAULT_MODEL"]

        # Reconcile the request with what this model family actually accepts.
        # Doing it here rather than at the call sites is what makes the roles in
        # config.py swappable: an agent asks for a model and a temperature, and
        # the reasoning budget / reasoning knobs / unsupported-parameter pruning
        # that a particular family needs are applied in one place.
        if temperature is not None:
            kwargs["temperature"] = temperature
        kwargs = apply_profile(model, kwargs)
        temperature = kwargs.pop("temperature", None)

        # A bound on every call. langchain-groq's default request_timeout is
        # None, which the Groq SDK takes as "no timeout": a half-open
        # connection then pinned a worker thread forever, and enough of them
        # stalled every request in the process. The timeout is per network
        # read, so a long streamed answer is unaffected.
        kwargs.setdefault(
            "timeout", float(config.settings.get("QA_MODEL_TIMEOUT_SECONDS", 60))
        )
        kwargs.setdefault("max_retries", int(config.settings.get("QA_MODEL_MAX_RETRIES", 2)))

        # Generate pool key (excluding api_key from key for security). The
        # profile-resolved kwargs are part of it, so two callers that differ
        # only in a dropped parameter share one client instead of building two.
        pool_key = self._get_pool_key(model, temperature, **kwargs)

        # Attach the Langfuse callback handler when observability is enabled.
        # It is a stateless, process-constant object, so it is appended to any
        # caller-provided callbacks and deliberately excluded from the pool key.
        from backend.langfuse import get_callback_handler

        langfuse_handler = get_callback_handler()
        if langfuse_handler is not None:
            callbacks = list(kwargs.pop("callbacks", []) or [])
            callbacks.append(langfuse_handler)
            kwargs["callbacks"] = callbacks

        # Token accounting, attached at the pool for the same reason the
        # Langfuse handler is: an answer is several model calls across the
        # clarifier, the retrieval scout and the two answer legs, and costing
        # them one call site at a time guarantees the next one added is missed.
        # Langfuse holds the traces; this holds the per-user numbers, which the
        # Langfuse metrics API cannot group by user.
        try:
            import wf_telemetry

            usage_handler = wf_telemetry.usage_callback(
                "foodscholar_llm",
                provider="groq",
                app="foodscholar",
                identity=_current_identity,
            )
            if usage_handler is not None:
                callbacks = list(kwargs.pop("callbacks", []) or [])
                callbacks.append(usage_handler)
                kwargs["callbacks"] = callbacks
        except Exception:  # never block client construction
            logger.debug("Usage callback unavailable", exc_info=True)

        # Thread-safe check and creation
        with self._lock:
            if pool_key not in self._pool:
                logger.info(f"Creating new ChatGroq instance: {pool_key}")

                if temperature is not None:
                    kwargs["temperature"] = temperature
                self._pool[pool_key] = ChatGroq(
                    model=model,
                    api_key=used_api_key,
                    **kwargs
                )
            else:
                logger.debug(f"Reusing existing ChatGroq instance: {pool_key}")

        return self._pool[pool_key]

    def clear_pool(self):
        """Clear all cached connections."""
        with self._lock:
            self._pool.clear()
            logger.info("Cleared all ChatGroq connections from pool")

    def get_pool_size(self) -> int:
        """Get the current number of connections in the pool."""
        with self._lock:
            return len(self._pool)

    def get_pool_keys(self) -> list:
        """Get all pool keys (for debugging)."""
        with self._lock:
            return list(self._pool.keys())


# Global connection pool instance
GROQ_CHAT = GroqConnectionPool()
