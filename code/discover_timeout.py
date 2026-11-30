"""DRAFT, not run. Hard wall-clock wrapper around methods.discover.

A signal-based timeout is unreliable inside multiprocessing workers, so this
spawns a short-lived child process that runs the PCMCI+ discovery and returns
its edge set through a queue. If the child does not finish within the budget,
it is terminated and the caller receives status='nonconverged' with no edge
set, so a pathological clique cannot consume unbounded time or memory.

Confirmation from the user is required before this is wired into the harness.
"""
from __future__ import annotations

import multiprocessing as mp

from methods import discover


def _child(queue, mat, cols, test, max_conds, tau_max, pc_alpha):
    try:
        edges = discover(mat, cols, test, tau_max=tau_max, pc_alpha=pc_alpha,
                         max_conds=max_conds)
        queue.put(("ok", list(edges)))
    except Exception as exc:  # surface any real failure rather than hanging
        queue.put(("error", repr(exc)))


def discover_bounded(mat, cols, test="parcorr", max_conds=4, timeout_s=240,
                     tau_max=2, pc_alpha=.05):
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=_child,
                       args=(queue, mat, cols, test, max_conds, tau_max,
                             pc_alpha))
    proc.start()
    proc.join(timeout_s)
    if proc.is_alive():
        proc.terminate()
        proc.join()
        return None, "nonconverged"
    if queue.empty():
        return None, "error"
    status, payload = queue.get()
    if status != "ok":
        return None, status
    return set(payload), "ok"
