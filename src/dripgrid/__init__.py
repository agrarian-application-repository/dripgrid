"""DripGrid on Testbed 3: one payload in, one prediction out, around Ubotica's csa.

    python -m dripgrid <payload.json> [--root DIR] [--csa PATH] [--config FILE]     (from app/)

Steps (one function each, each logged to <work>/runs/<name>/logs/NN_<step>.txt):
    01 raw  02 cleaned  03 binned  04 window  05 context  06 scaled  07 input .bin
    08 csa  09 mxo  10 moisture  11 output
Standalone: the standard library and numpy only. See README.md.
"""
