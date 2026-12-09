#!/usr/bin/env python
"""Build the public four-class benchmark from a checkout of the DBG4ETH repository.

Example::

    git clone https://github.com/msy0513/DBG4ETH-main
    python scripts/build_public_benchmark.py --dbg4eth-root DBG4ETH-main --out-dir data/public

Equivalent to ``python -m ethau.data.public_benchmark``. The commit of the checkout
is recorded in the dataset. The loader was verified against commit
3d129eb86cc698017e6417ca940cd09a551a3968; it re-checks the structure of the files
on every run and stops if they have changed.
"""

from ethau.data.public_benchmark import main

if __name__ == "__main__":
    main()
