"""FastAPI application for Swiggy Care Copilot (completed in Part F)."""
from fastapi import FastAPI

app = FastAPI(title="Swiggy Care Copilot", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    """Return basic service health status."""
    return {"status": "ok", "model_version": "uninitialized"}
