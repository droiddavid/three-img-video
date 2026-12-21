"""Start the API on the configured port (default 8002): python run.py"""
import os

import uvicorn

from app.core.config import settings

if __name__ == "__main__":
    # Poll for file changes: on Windows, edits made by other tools (or synced folders) don't always raise
    # change events, and the server would keep running old code until restarted by hand.
    os.environ.setdefault("WATCHFILES_FORCE_POLLING", "true")
    uvicorn.run("app.main:app", host="127.0.0.1", port=settings.port, reload=True)
