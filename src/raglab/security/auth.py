"""Principals built only from verified token claims (Chapter 18)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from raglab.core.errors import AccessDeniedError
from raglab.core.optional import optional_import, require

jwt = optional_import("jwt")
REQUIRED_CLAIMS = ("exp", "sub", "tid")
ATTRIBUTE_CLAIMS = ("department", "country", "clearance")


# region book: ch18-principal-built-only-verified
@dataclass(frozen=True, slots=True)
class Principal:
    user_id: str
    tenant_id: str
    roles: frozenset[str] = frozenset()
    groups: frozenset[str] = frozenset()
    attributes: Mapping[str, Any] = field(default_factory=dict, hash=False, compare=False)


def principal_from_claims(claims: Mapping[str, Any]) -> Principal:
    """Identity comes only from verified claims, never from request bodies or headers."""
    return Principal(
        user_id=str(claims["sub"]),
        tenant_id=str(claims["tid"]),
        roles=frozenset(claims.get("roles", [])),
        groups=frozenset(claims.get("groups", [])),
        attributes={k: claims[k] for k in ATTRIBUTE_CLAIMS if k in claims},
    )


class TokenVerifier:
    """Verify signature, issuer, audience and expiry (RS256 via JWKS, or shared HS256)."""

    def __init__(
        self,
        *,
        issuer: str,
        audience: str,
        jwks_url: str | None = None,
        hs256_secret: str | None = None,
    ) -> None:
        if not (jwks_url or hs256_secret):
            raise ValueError("configure jwks_url (RS256) or hs256_secret")
        self._jwt = require(jwt, "PyJWT", "security")
        self.issuer, self.audience, self._secret = issuer, audience, hs256_secret
        self._jwks = self._jwt.PyJWKClient(jwks_url) if jwks_url else None

    def __call__(self, token: str) -> Principal:
        try:
            if self._jwks is not None:
                key, algorithms = self._jwks.get_signing_key_from_jwt(token).key, ["RS256"]
            else:
                key, algorithms = self._secret, ["HS256"]
            claims = self._jwt.decode(
                token,
                key,
                algorithms=algorithms,
                issuer=self.issuer,
                audience=self.audience,
                options={"require": list(REQUIRED_CLAIMS)},
            )
        except self._jwt.PyJWTError as exc:
            raise AccessDeniedError(f"invalid token: {exc}") from exc
        return principal_from_claims(claims)


# endregion
