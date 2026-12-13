import os

bind = f"0.0.0.0:{os.environ.get('PORT', '8080')}"
workers = 1
threads = 2
timeout = 120


def post_worker_init(worker):
    """Trigger background warmup only after the worker has finished importing app."""
    try:
        from app import warmup_async

        warmup_async()
    except Exception:
        pass
