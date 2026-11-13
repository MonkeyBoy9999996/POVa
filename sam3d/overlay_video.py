#!/usr/bin/env python3
"""SAM 3D Body mesh chest-logo overlay (scaffold)."""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Input video file")
    parser.add_argument("output", type=Path, help="Output MP4 video file")
    args = parser.parse_args()

    args.input = args.input.expanduser().resolve()
    if not args.input.is_file():
        parser.error(f"Input video does not exist: {args.input}")
    args.output = args.output.expanduser().resolve()
    if args.output == args.input:
        parser.error("Output must differ from the input video")
    return args


def main() -> int:
    args = parse_args()
    print(
        f"Input: {args.input}\nOutput: {args.output}\n"
        "SAM 3D Body mesh overlay is not implemented yet.",
        flush=True,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
