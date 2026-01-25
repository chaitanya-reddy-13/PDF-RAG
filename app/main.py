"""FastAPI application entry point."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from app.config import settings
from app.api.routes import router

# Configure logging
log_level = settings.log_level.upper()
if settings.log_file:
    logger.add(
        settings.log_file,
        rotation="10 MB",
        retention="7 days",
        level=log_level,
    )
logger.info(f"Logging configured: level={log_level}, file={settings.log_file}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown events."""
    # Startup
    logger.info("Starting PDF-RAG API server...")
    logger.info("Initializing components...")

    # Components will be initialized lazily on first request
    # This avoids blocking startup if there are issues

    yield

    # Shutdown
    logger.info("Shutting down PDF-RAG API server...")


# Create FastAPI app
app = FastAPI(
    title="PDF-RAG System",
    description="Agentic multimodal RAG system for PDF document processing",
    version="1.0.0",
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(router)


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "PDF-RAG System API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/health",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
