"""Run the dashboard on a background thread (uvicorn)."""

from __future__ import annotations

import threading
import time

from dashboard.app import create_app


class Handle:
    def __init__(self, server, thread) -> None:
        self._server, self._thread = server, thread

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(5)


def start(hub, store, settings, *, host: str | None = None, port: int | None = None) -> Handle:
    import uvicorn

    cfg = uvicorn.Config(create_app(hub, store, settings), host=host or settings.dashboard_host,
                         port=settings.dashboard_port if port is None else port, log_level="warning",
                         access_log=False, lifespan="off")
    server = uvicorn.Server(cfg)
    t = threading.Thread(target=server.run, name="dashboard", daemon=True)
    t.start()
    for _ in range(100):  # wait until it listens, or fail loudly (port busy)
        if server.started:
            break
        if not t.is_alive():
            raise RuntimeError(f"dashboard could not listen on {cfg.host}:{cfg.port}")
        time.sleep(0.05)
    return Handle(server, t)
