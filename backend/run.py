"""Start the API on the configured port (default 8002): python run.py"""
import os

import uvicorn

from app.core.config import settings

if __name__ == "__main__":
    # Poll for file changes: on Windows, edits made by other tools (or synced folders) don't always raise
    # change events, and the server would keep running old code until restarted by hand.
    os.environ.setdefault("WATCHFILES_FORCE_POLLING", "true")
    # Keep idle connections open longer than the browser-side proxy (Vite's Node agent keeps them ~5 s): otherwise the
    # proxy can reuse a connection the server has just closed, and the request fails as a "500" that never reached us.
    uvicorn.run("app.main:app", host="127.0.0.1", port=settings.port, reload=True, timeout_keep_alive=75)
