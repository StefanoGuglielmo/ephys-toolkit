#!/usr/bin/env python3
import multiprocessing
import os
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    # The packaged Windows apps have no console; progress bars and warnings would fail writing to it
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w"))
    if "--self-test" in sys.argv:
        from ephys_toolkit.selftest import run
        sys.exit(run("preprocessing", full="full" in sys.argv))
    from ephys_toolkit.preprocessing_gui import main
    main()
