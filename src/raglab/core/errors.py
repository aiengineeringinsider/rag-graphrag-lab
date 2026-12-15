"""Exception hierarchy. Callers catch the narrowest class that changes their decision."""

from __future__ import annotations


class RagLabError(Exception):
    """Base class for every error raised by raglab."""


class ConfigurationError(RagLabError):
    """Settings are missing or inconsistent. Raised at startup, never per request."""


class ProviderError(RagLabError):
    """A model or embedding provider failed.

    ``retryable`` is true for timeouts, rate limits, and 5xx responses, where the
    same request may succeed later or on another provider.
    """

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        retryable: bool,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.retryable = retryable
        self.status_code = status_code


class ValidationFailedError(RagLabError):
    """Model output failed a schema, citation, or grounding check."""


class AccessDeniedError(RagLabError):
    """The caller may not read or change the requested resource."""


class TenantIsolationError(AccessDeniedError):
    """A result crossed a tenant boundary. Always a bug, never a user error."""
