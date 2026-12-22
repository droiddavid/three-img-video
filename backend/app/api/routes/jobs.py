from fastapi import APIRouter

from app.core import jobs

router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.get("/{job_id}")
def job_progress(job_id: str):
    return jobs.PROGRESS.get(job_id, {"phase": "unknown"})


@router.post("/{job_id}/cancel")
async def cancel_job(job_id: str):
    """Stop a running generation, refinement round or photo-to-3D build right now."""
    return {"stopped": jobs.cancel(jobs.clean_id(job_id))}
