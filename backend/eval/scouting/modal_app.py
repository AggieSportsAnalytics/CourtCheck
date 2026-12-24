"""Run the scouting-report comparison on Modal, where the production OpenAI key
lives (Modal secret "openai-secrets"). Ephemeral: `modal run` starts a CPU
container for the duration of the run and deploys nothing.

    python -m backend.eval.scouting.cases --export        # once; read-only, gitignored
    modal run backend/eval/scouting/modal_app.py           # writes .cache/results.json
    python -m backend.eval.scouting.summarize               # metrics + frontend-parse check

With OPENAI_API_KEY set locally, `python -m backend.eval.scouting.modal_app
--local` runs the same comparison without Modal.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

RESULTS = Path(__file__).resolve().parent / ".cache" / "results.json"
# gpt-4o-mini shuts down on 2027-01-14, so its two variants (legacy-gpt-4o-mini,
# gpt-4o-mini-structured) run only when passed with --variants.
DEFAULT_VARIANTS = "gpt-6-luna-none,gpt-6-luna-low,gpt-6.1-terra-low"
DEFAULT_JUDGED = "gpt-6-luna-none,gpt-6-luna-low,gpt-6.1-terra-low"

app = modal.App("courtcheck-scouting-eval")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("openai>=2,<3", "httpx")
    .add_local_python_source("backend")
)


@app.function(image=image, secrets=[modal.Secret.from_name("openai-secrets")], timeout=1800)
def run_remote(cases: list[dict], variants: list[str], repeats: int, judged: list[str]) -> dict:
    from backend.eval.scouting.harness import run_all
    return run_all(cases, variants, repeats, judged)


def _write(results: dict, variants: list[str], repeats: int, path: Path = RESULTS) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"variants": variants, "repeats": repeats, **results}))
    print(f"Wrote {len(results['generations'])} generations and {len(results['judgments'])} judgments to {path}")


@app.local_entrypoint()
def main(variants: str = DEFAULT_VARIANTS, repeats: int = 2, judged: str = DEFAULT_JUDGED, out: str = ""):
    from backend.eval.scouting.cases import load_cases
    names = variants.split(",")
    results = run_remote.remote(load_cases(), names, repeats, [j for j in judged.split(",") if j])
    _write(results, names, repeats, Path(out) if out else RESULTS)


if __name__ == "__main__" and "--local" in sys.argv:
    from backend.eval.scouting.cases import load_cases
    from backend.eval.scouting.harness import run_all
    names = DEFAULT_VARIANTS.split(",")
    _write(run_all(load_cases(), names, 2, DEFAULT_JUDGED.split(",")), names, 2)
