"""Per-tenant envelope encryption with crypto-shredding (Chapter 18)."""

from __future__ import annotations

from cryptography.fernet import Fernet


# region book: ch18-per-tenant-envelope-encryption
class TenantKeyring:
    """Data keys per tenant, wrapped by a master key (stand-in for a KMS)."""

    def __init__(self, master_key: bytes):
        self.master = Fernet(master_key)
        self.wrapped: dict[str, bytes] = {}

    def _data_key(self, tenant_id: str) -> Fernet:
        if tenant_id not in self.wrapped:
            self.wrapped[tenant_id] = self.master.encrypt(Fernet.generate_key())
        return Fernet(self.master.decrypt(self.wrapped[tenant_id]))

    def encrypt(self, tenant_id: str, plaintext: str) -> bytes:
        return self._data_key(tenant_id).encrypt(plaintext.encode("utf-8"))

    def decrypt(self, tenant_id: str, token: bytes) -> str:
        if tenant_id not in self.wrapped:
            raise KeyError("key destroyed or unknown tenant")
        return self._data_key(tenant_id).decrypt(token).decode("utf-8")

    def shred(self, tenant_id: str) -> None:
        """Destroy the tenant's data key: every ciphertext under it becomes unreadable."""
        self.wrapped.pop(tenant_id, None)


# endregion
