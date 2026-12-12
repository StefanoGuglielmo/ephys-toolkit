#!/usr/bin/env python3
import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    if "--self-test" in sys.argv:
        from ephys_toolkit.selftest import run
        sys.exit(run("preprocessing", full="full" in sys.argv))
    from ephys_toolkit.preprocessing_gui import main
    main()
