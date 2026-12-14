import os

import uvicorn

if __name__ == "__main__":
    # Keep native numeric libraries from competing with the inference workers.
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(name, "1")
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, ws="websockets-sansio",
                ws_max_size=6400, ws_per_message_deflate=False)
