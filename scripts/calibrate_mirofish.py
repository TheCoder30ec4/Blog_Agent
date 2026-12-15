"""Calibration: a deliberately dull post and a good post, twice each, through the real MiroFish service.

Needs MIROFISH_URL (+ the compose stack running). Costs LLM calls; run by hand:
    python scripts/calibrate_mirofish.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.tools.mirofish import simulate  # noqa: E402
from agents.utils.settings import get_settings  # noqa: E402

DULL = "New post: we updated some things. Read more on our blog."
GOOD = ("We cut our CI build time from 14 minutes to 5 by caching one thing everyone forgets. "
        "Here is the exact config and the three mistakes that cost us a week.")


def main() -> int:
    if not get_settings().mirofish_url:
        print("MIROFISH_URL is empty: nothing to calibrate")
        return 1
    scores: dict[str, list[int]] = {"dull": [], "good": []}
    for _ in range(2):
        for name, text in (("dull", DULL), ("good", GOOD)):
            t = time.monotonic()
            r = simulate(text, network="x")
            mins = (time.monotonic() - t) / 60
            print(f"{name}: status={r.status} score={r.score} engaged={r.engaged}/{r.agents} "
                  f"likes={r.likes} comments={r.comments} {mins:.1f} min {r.note}")
            if r.score is not None:
                scores[name].append(r.score)
    if not (scores["dull"] and scores["good"]):
        print("not enough finished runs to compare")
        return 1
    d, g = max(scores["dull"]), min(scores["good"])
    print(f"dull={scores['dull']} good={scores['good']} bar={get_settings().mirofish_bar}")
    print("dull < good:", "YES" if d < g else "NO (worst good vs best dull)")
    return 0 if d < g else 1


if __name__ == "__main__":
    sys.exit(main())
