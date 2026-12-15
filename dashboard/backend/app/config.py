"""Configuration shared by the local and hosted dashboard."""

from dataclasses import dataclass
import os
from urllib.parse import urlsplit

LOOPBACK_HOSTS = ("127.0.0.1", "localhost")
RAILWAY_HEALTH_HOST = "healthcheck.railway.app"


@dataclass(frozen=True)
class Settings:
    public_origins: tuple[str, ...] = ()
    railway: bool = False

    @classmethod
    def from_env(cls):
        origins = [
            value.rstrip("/")
            for key in ("RENDER_EXTERNAL_URL", "RESPIRATRACK_PUBLIC_URL")
            if (value := os.environ.get(key))
        ]
        railway_domain = os.environ.get("RAILWAY_PUBLIC_DOMAIN")
        if railway_domain:
            origins.append(f"https://{railway_domain}")
        for origin in origins:
            url = urlsplit(origin)
            if (url.scheme != "https" or not url.hostname or url.username or url.password
                    or url.path or url.query or url.fragment or url.hostname == RAILWAY_HEALTH_HOST):
                raise ValueError("Configure a public HTTPS origin without a path or credentials.")
        return cls(tuple(dict.fromkeys(origins)), railway=bool(railway_domain or os.environ.get("RAILWAY_SERVICE_ID")))

    @property
    def allowed_hosts(self):
        hosts = [*LOOPBACK_HOSTS, *(urlsplit(origin).hostname for origin in self.public_origins)]
        if self.railway:
            hosts.append(RAILWAY_HEALTH_HOST)
        return hosts

    def allows_socket(self, host, origin, scheme):
        if self.public_origins or self.railway:
            # Compare against explicit HTTPS origins behind TLS termination.
            # Client-provided proxy headers cannot change the allowed origins.
            return origin in self.public_origins and origin == f"https://{host}"
        expected = f"{'https' if scheme == 'wss' else 'http'}://{host}"
        return origin is None or origin == expected
