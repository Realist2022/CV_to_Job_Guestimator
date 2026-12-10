"""Time one full match against the DEPLOYED fine-tuned model, step by step.

    uv run python scripts/time_match.py                       # all sample listings
    uv run python scripts/time_match.py path/to/listing.txt   # one listing

Runs the same MatchingPipeline as /api/match (requirements -> matching, with
the overall-experience step alongside), with the pinned serving CV and the
`cv-guestimator-modal` model, using MODAL_INFERENCE_URL / MODAL_API_KEY (and
GOOGLE_API_KEY for the Gemini fallback) from .env.

For each step it prints how long it took and roughly how many tokens the
model wrote (JSON length / 4). At ~32 tokens/s on the L4, the token count is
most of the time, so this shows which step to shorten.

Warm the model first (scripts/time_modal.py) so a cold start doesn't land in
the first listing's numbers.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_pipeline_model_names  # noqa: E402  (loads .env)
from src.model.adapters import client_for_role  # noqa: E402
from src.services.cv_store import load_serving_cv  # noqa: E402
from src.services.document_parser import JobListing  # noqa: E402
from src.services.llm_client import FallbackInstructorClient  # noqa: E402
from src.services.matching_pipeline import MatchingPipeline  # noqa: E402

# Same model the Cloud Run deployment uses (scripts/deploy_cloudrun.sh).
os.environ["MODEL_EVALUATION"] = "cv-guestimator-modal"

SAMPLES = ROOT / "scripts" / "sample_listings"


def _tokens(model) -> int:
    return len(model.model_dump_json()) // 4


def _fell_back(client) -> bool:
    return isinstance(client, FallbackInstructorClient) and client.fallback_used


def time_one(path: Path) -> None:
    listing = JobListing.from_text(path.read_text(encoding="utf-8"), label="job listing")
    cv = load_serving_cv()
    eval_client = client_for_role("evaluation")
    experience_client = client_for_role("evaluation")
    pipeline = MatchingPipeline(eval_client, experience_client=experience_client)

    started = time.monotonic()
    result = pipeline.run(listing, cv, verbose=False)
    total = time.monotonic() - started

    sizes = {
        "overall_experience_extraction": _tokens(result.overall_experience),
        "job_requirements_extraction": sum(
            len(r.model_dump_json()) // 4 for r in result.skills_eval.job_requirements
        ),
        # The model writes one verdict per requirement; this approximates it
        # from the merged result without the requirement texts themselves.
        "skill_matching": len(
            result.skills_eval.model_dump_json(exclude={"job_requirements"})
        ) // 4,
    }
    print(f"\n{path.name}")
    for span in result.trace:
        approx = sizes.get(span.step)
        extra = f"  ~{approx} tokens out" if approx is not None else ""
        print(f"  {span.step:<32} {span.duration_seconds:6.1f}s{extra}")
    print(f"  {'TOTAL':<32} {total:6.1f}s")
    print(
        f"  roles={len(result.overall_experience.candidate_roles)}"
        f"  requirements={len(result.skills_eval.job_requirements)}"
        f"  score={result.scorecard.final_relevance}"
        f"  gemini fallback: requirements/matching={_fell_back(eval_client)}"
        f" experience={_fell_back(experience_client)}"
    )


def main() -> None:
    print(f"model: {load_pipeline_model_names()['evaluation']}")
    paths = [Path(p) for p in sys.argv[1:]] or sorted(SAMPLES.glob("*.txt"))
    for path in paths:
        try:
            time_one(path)
        except Exception as exc:  # keep going so one bad listing doesn't hide the rest
            print(f"\n{path.name}\n  FAILED: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
