import asyncio
import logging
import signal
from contextlib import suppress
from time import perf_counter

from campus_copilot.ai.evaluation.runner import run as evaluate
from campus_copilot.core.config import Settings
from campus_copilot.core.log import configure_logging
from campus_copilot.core.runtime import Runtime
from campus_copilot.domain.models import InvalidDocument, Unavailable
from campus_copilot.domain.operations import Lease
from campus_copilot.infrastructure.vectors import QdrantIndex

logger = logging.getLogger(__name__)


async def _renew(runtime: Runtime, lease: Lease) -> None:
    while True:
        await asyncio.sleep(runtime.settings.job_lease / 3)
        if not await asyncio.to_thread(runtime.jobs.renew, lease):
            return


async def process(runtime: Runtime, lease: Lease) -> None:
    started = perf_counter()
    renewal = asyncio.create_task(_renew(runtime, lease))
    try:
        extra = {"job_id": str(lease.id), "operation": lease.kind, "retry": lease.attempt - 1}
        if lease.kind == "ingestion":
            applied = await asyncio.to_thread(runtime.ingest.execute, lease)
        else:
            profile = await asyncio.to_thread(runtime.jobs.evaluation_profile, lease)
            results = await evaluate(runtime, profile)
            # Retain row-level errors, but surface a terminal failure if inference could not run.
            if not any(
                row.get("response", {}).get("status")
                in {
                    "answered",
                    "insufficient_evidence",
                    "clarification_required",
                }
                for row in results["cases"]
            ):
                raise Unavailable("Evaluation did not complete any generation cases")
            applied = await asyncio.to_thread(runtime.jobs.finish_evaluation, lease, results)
        logger.info(
            "job_finished",
            extra={
                **extra,
                "status": "succeeded" if applied else "not_applied",
                "duration_ms": round((perf_counter() - started) * 1000, 2),
            },
        )
    except InvalidDocument as exc:
        await asyncio.to_thread(runtime.jobs.fail, lease, str(exc), permanent=True)
        logger.warning("job_rejected", extra={**extra, "error_category": exc.code})
    except Exception as exc:
        message = (
            str(exc) if isinstance(exc, Unavailable) else "Processing failed. Check worker logs."
        )
        await asyncio.to_thread(runtime.jobs.fail, lease, message, permanent=False)
        logger.error("job_failed", extra={**extra, "error_category": type(exc).__name__})
    finally:
        renewal.cancel()
        with suppress(asyncio.CancelledError):
            try:
                await renewal
            except Exception as exc:
                logger.warning("lease_renewal_failed", extra={"error_category": type(exc).__name__})


def collect(runtime: Runtime) -> int:
    garbage = runtime.documents.garbage(50)
    for collection, partition in garbage:
        index = QdrantIndex(runtime.vector_client, collection, runtime.embedding.dimension)
        index.delete(partition)
        runtime.documents.forget_stage(partition)
    return len(garbage)


async def serve(settings: Settings) -> None:
    configure_logging()
    runtime = Runtime(settings)
    stopping = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, stopping.set)
    next_cleanup = 0.0
    try:
        while not stopping.is_set():
            try:
                if loop.time() >= next_cleanup:
                    next_cleanup = loop.time() + 60
                    await asyncio.to_thread(collect, runtime)
                lease = await asyncio.to_thread(runtime.jobs.claim)
                if lease:
                    await process(runtime, lease)
                    continue
            except Exception as exc:
                logger.error("worker_poll_failed", extra={"error_category": type(exc).__name__})
            with suppress(TimeoutError):
                await asyncio.wait_for(stopping.wait(), settings.worker_poll)
    finally:
        for signum in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(signum)
        await runtime.close()
