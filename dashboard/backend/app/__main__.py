import os

import uvicorn

if __name__ == "__main__":
    # Keep native numeric libraries from competing with the inference workers.
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    host = os.environ.get("RESPIRATRACK_HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "10000" if host == "0.0.0.0" else "8000"))
    uvicorn.run("app.main:app", host=host, port=port, proxy_headers=False,
                ws="websockets-sansio", ws_max_size=6400, ws_per_message_deflate=False,
                ws_ping_interval=20, ws_ping_timeout=20, timeout_graceful_shutdown=10)
