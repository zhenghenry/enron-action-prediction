"""Rebuild the archive from the raw data, retaining the independent pilot artifacts."""

import argparse

from dense import encode
from export import export
from gallery import gallery
from package import package
from pools import pools
from pairs import build
from prepare import prepare
from retrieve import retrieval
from screening import screen

if __name__ == "__main__":
    steps = dict(
        prepare=prepare,
        pairs=lambda: build(True),
        screen=screen,
        retrieve=retrieval,
        embed=encode,
        export=export,
        review=gallery,
        package=package,
        pools=pools,
    )
    p = argparse.ArgumentParser()
    p.add_argument("--from-step", choices=list(steps), default="prepare")
    p.add_argument("--through", choices=list(steps), default="pools")
    args = p.parse_args()
    names = list(steps)
    start, end = names.index(args.from_step), names.index(args.through)
    if end < start:
        p.error("Choose steps in chronological order")
    for k in names[start : end + 1]:
        print("Starting", k, flush=True)
        steps[k]()
