import ipaddress
import uvicorn
from . import config


def _is_loopback(host: str) -> bool:
    if host in ("localhost",):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


if __name__ == "__main__":
    cfg = config.load()
    host = cfg["host"]
    if not _is_loopback(host):
        # Sicherheitsregel: der Server darf nur von diesem Computer aus erreichbar sein.
        print("Warnung: host '%s' ist keine Loopback-Adresse und wird ignoriert. Es wird 127.0.0.1 benutzt." % host)
        host = "127.0.0.1"
    uvicorn.run("server.app:app", host=host, port=int(cfg["port"]), log_level="warning")