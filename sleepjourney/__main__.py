"""sleepjourney command line.

    sleepjourney poc "Appalachian midnight flight" --segments "drizzle storm,deep foggy forest,rocky mountain pass"
"""
from __future__ import annotations

import argparse
import random
import sys

from . import config


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="sleepjourney")
    p.add_argument("--root", help="working folder (defaults to the one chosen during setup)")
    sub = p.add_subparsers(dest="cmd", required=True)

    poc = sub.add_parser("poc", help="render a short flyover proof of concept")
    poc.add_argument("prompt")
    poc.add_argument("--segments", default="drizzle storm,deep foggy forest,rocky mountain pass",
                     help="comma-separated journey segments, in order")
    poc.add_argument("--minutes", type=float, default=2.0)
    poc.add_argument("--speed", type=float, default=1.0,
                     help="camera speed in pixels per frame (1.0 crosses the screen in about a minute)")
    poc.add_argument("--fps", type=int, default=30)
    poc.add_argument("--seed", type=int, default=None)
    poc.add_argument("--no-binaural", action="store_true")
    poc.add_argument("--carrier", type=float, default=200.0, help="binaural carrier frequency in Hz")
    poc.add_argument("--beat-start", type=float, default=10.0)
    poc.add_argument("--beat-end", type=float, default=3.0)

    args = p.parse_args(argv)
    paths = config.load(args.root)

    if args.cmd == "poc":
        from . import poc as poc_mod
        segments = [s.strip() for s in args.segments.split(",") if s.strip()]
        seed = args.seed if args.seed is not None else random.randint(1, 2**31 - 1)
        seconds = args.minutes * 60
        binaural_cfg = None if args.no_binaural else {
            "carrier_hz": args.carrier, "beat_start_hz": args.beat_start, "beat_end_hz": args.beat_end,
            "glide_s": seconds * 0.75, "level_db": -18.0,
        }
        poc_mod.run(paths, args.prompt, segments, args.minutes, args.speed, args.fps, seed, binaural_cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
