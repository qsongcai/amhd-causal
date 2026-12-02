"""LPCMCI wrapper and unified PAG scoring for the latent-confounding experiments.

LPCMCI outputs a partial ancestral graph (PAG). To compare it fairly with
PCMCI+ (a CPDAG) we parse every tigramite graph with the same function and
report two separate layers:

* adjacency (skeleton) TPR/FDR, which ignores edge orientation;
* arrowhead precision/recall on the directed endpoints, plus the count of
  misoriented contemporaneous edges.

Edge marks follow the tigramite convention: a graph entry ``graph[i, j, tau]``
describes the link from variable i at lag tau to variable j at lag 0, and an
arrowhead at the j endpoint is encoded by the final character ``>``.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np


def _node_index(name, cols):
    """Map a node label such as 'x4_lag1' to (column index, lag)."""
    var, lag = name.rsplit("_lag", 1)
    return cols.index(var), int(lag)


def ground_truth_sets(gt, cols):
    """Return (adjacency keys, arrow keys) from named directed ground truth.

    A lagged edge is keyed by (i, tau, j). A contemporaneous edge is keyed by
    ('c', min(i, j), max(i, j)) for adjacency, while arrows keep their order.
    """
    gt_adj, gt_arrow = set(), set()
    for src, dst in gt:
        i, tau = _node_index(src, cols)
        j, _ = _node_index(dst, cols)
        gt_arrow.add((i, tau, j))
        if tau == 0:
            gt_adj.add(("c", min(i, j), max(i, j)))
        else:
            gt_adj.add((i, tau, j))
    return gt_adj, gt_arrow


def parse_tigramite_graph(graph, d, tau_max):
    """Parse a tigramite graph into (adjacency keys, arrow keys).

    Lagged links are read directly. Contemporaneous links are deduplicated
    over the unordered pair, and each arrowhead endpoint is recorded with its
    direction. A bidirected mark '<->' contributes arrowheads on both ends.
    """
    adj, arrows = set(), set()
    # Lagged links: each (i, j, tau>=1) entry is unique.
    for i in range(d):
        for j in range(d):
            for tau in range(1, tau_max + 1):
                mark = str(graph[i, j, tau])
                if mark == "":
                    continue
                adj.add((i, tau, j))
                if mark.endswith(">"):
                    arrows.add((i, tau, j))
    # Contemporaneous links: inspect each unordered pair once.
    for a in range(d):
        for b in range(a + 1, d):
            m_ab = str(graph[a, b, 0])
            m_ba = str(graph[b, a, 0])
            if m_ab == "" and m_ba == "":
                continue
            adj.add(("c", a, b))
            # Arrowhead at b when the a->b entry ends with '>'.
            if m_ab.endswith(">"):
                arrows.add((a, 0, b))
            # Arrowhead at a when the b->a entry ends with '>'.
            if m_ba.endswith(">"):
                arrows.add((b, 0, a))
    return adj, arrows


def _safe_rate(num, den):
    return num / den if den else 0.0


def pag_metrics(graph, gt, cols, tau_max):
    """Adjacency TPR/FDR, arrowhead recall/precision, contemporaneous errors."""
    d = len(cols)
    gt_adj, gt_arrow = ground_truth_sets(gt, cols)
    pred_adj, pred_arrow = parse_tigramite_graph(graph, d, tau_max)

    adj_tp = len(pred_adj & gt_adj)
    adj_tpr = _safe_rate(adj_tp, len(gt_adj))
    adj_fdr = _safe_rate(len(pred_adj - gt_adj), len(pred_adj))

    arr_tp = len(pred_arrow & gt_arrow)
    arrow_recall = _safe_rate(arr_tp, len(gt_arrow))
    arrow_precision = _safe_rate(arr_tp, len(pred_arrow))

    # Contemporaneous arrows that point the wrong way or have no true basis.
    contemp_pred = {k for k in pred_arrow if k[1] == 0}
    contemp_gt = {k for k in gt_arrow if k[1] == 0}
    contemp_errors = len(contemp_pred - contemp_gt)
    return {
        "adj_tpr": adj_tpr,
        "adj_fdr": adj_fdr,
        "arrow_recall": arrow_recall,
        "arrow_precision": arrow_precision,
        "contemp_errors": contemp_errors,
        "n_pred_adj": len(pred_adj),
        "n_pred_arrow": len(pred_arrow),
    }


def run_lpcmci(data, cols, tau_max=2, pc_alpha=0.05, max_p_global=None,
               max_q_global=None):
    """Run LPCMCI and return the raw tigramite graph array."""
    from tigramite import data_processing as pp
    from tigramite.lpcmci import LPCMCI
    from tigramite.independence_tests.parcorr import ParCorr

    kwargs = {}
    if max_p_global is not None:
        kwargs["max_p_global"] = max_p_global
    if max_q_global is not None:
        kwargs["max_q_global"] = max_q_global
    lpcmci = LPCMCI(
        dataframe=pp.DataFrame(np.asarray(data), var_names=cols),
        cond_ind_test=ParCorr(),
        verbosity=0,
    )
    return lpcmci.run_lpcmci(tau_min=0, tau_max=tau_max, pc_alpha=pc_alpha,
                             **kwargs)["graph"]


def run_pcmciplus_graph(data, cols, tau_max=2, pc_alpha=0.05, max_conds=None):
    """Run PCMCI+ and return the raw graph, for the unified PAG parser."""
    from tigramite import data_processing as pp
    from tigramite.pcmci import PCMCI
    from tigramite.independence_tests.parcorr import ParCorr

    pcmci = PCMCI(
        dataframe=pp.DataFrame(np.asarray(data), var_names=cols),
        cond_ind_test=ParCorr(),
        verbosity=0,
    )
    return pcmci.run_pcmciplus(tau_min=0, tau_max=tau_max, pc_alpha=pc_alpha,
                               max_conds_dim=max_conds)["graph"]
