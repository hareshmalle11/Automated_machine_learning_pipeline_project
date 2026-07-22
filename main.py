import os
import uvicorn

if __name__ == "__main__":
    # Get port from environment (Render sets this dynamically)
    port = int(os.environ.get("PORT", 8000))
    # Disable reload in production (when PORT is set) to save resources
    reload_mode = False if os.environ.get("PORT") else True
    uvicorn.run("backend.main:app", host="0.0.0.0", port=port, reload=reload_mode)

