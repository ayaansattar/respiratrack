"""Configuration shared by the local and hosted dashboard."""

from dataclasses import dataclass
import os
from urllib.parse import urlsplit

LOOPBACK_HOSTS = ("127.0.0.1", "localhost")


@dataclass(frozen=True)
class Settings:
    public_origins: tuple[str, ...] = ()

    @classmethod
    def from_env(cls):
        origins = [
            value.rstrip("/")
            for key in ("RENDER_EXTERNAL_URL", "RESPIRATRACK_PUBLIC_URL")
            if (value := os.environ.get(key))
        ]
        for origin in origins:
            url = urlsplit(origin)
            if (url.scheme != "https" or not url.hostname or url.username or url.password
                    or url.path or url.query or url.fragment):
                raise ValueError("Configure a public HTTPS origin without a path or credentials.")
        return cls(tuple(dict.fromkeys(origins)))

    @property
    def allowed_hosts(self):
        return [*LOOPBACK_HOSTS, *(urlsplit(origin).hostname for origin in self.public_origins)]

    def allows_socket(self, host, origin, scheme):
        if self.public_origins:
            # Compare against explicit HTTPS origins behind TLS termination.
            # Client-provided proxy headers cannot change the allowed origins.
            return origin in self.public_origins and origin == f"https://{host}"
        expected = f"{'https' if scheme == 'wss' else 'http'}://{host}"
        return origin is None or origin == expected
