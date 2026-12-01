# ********************************************************************************
# * Copyright (c) 2026 the Qrisp authors
# *
# * This program and the accompanying materials are made available under the
# * terms of the Eclipse Public License 2.0 which is available at
# * http://www.eclipse.org/legal/epl-2.0.
# *
# * This Source Code may also be made available under the following Secondary
# * Licenses when the conditions for such availability set forth in the Eclipse
# * Public License, v. 2.0 are satisfied: GNU General Public License, version 2
# * with the GNU Classpath Exception which is
# * available at https://www.gnu.org/software/classpath/license.html.
# *
# * SPDX-License-Identifier: EPL-2.0 OR GPL-2.0 WITH Classpath-exception-2.0
# ********************************************************************************

r"""Sparsity oracle O_C of arXiv:2510.08644 (Sec. III): phase oracle O_phi and validation oracle O_s.

The occupation string $|j\rangle$ holds mode $k$ on qubit $k$; index registers hold mode labels little-endian.
"""

from qrisp.core.gate_application_functions import cx

from .sq_gates import ceil_log2, comparison, require_distinct, single_control, sw_conjugate, x_if, z_if

MIN_MODES = 2  # the oracles act on at least two modes
TWO_BODY_ANCILLAS = 4  # the occupation copies of both O_s stages

# Required occupations (j_p, j_q) of a^dag_p a_q, a^dag_p a^dag_q and a_p a_q
_KINDS = {"adag_a": (0, 1), "adag_adag": (0, 0), "a_a": (1, 1)}


def _check_kind(kind):
    if kind not in _KINDS:
        raise ValueError(f"unknown operator kind {kind!r}; expected one of {sorted(_KINDS)}")


def _check_indices(p, q, j):
    n = len(j)
    if n < MIN_MODES:
        raise ValueError(f"the oracles need at least {MIN_MODES} modes, got {n}")

    # Each index register holds a mode label of ceil(log2 n) bits
    need = ceil_log2(n)
    if len(p) != need or len(q) != need:
        raise ValueError(f"index registers need {need} qubits for {n} modes, got {len(p)} and {len(q)}")


def lad(j):
    r"""CNOT ladder of Fig. 4 from the most significant end: qubit $k$ ends as $j_k \oplus \dots \oplus j_{n-1}$.

    The text starts the ladder at the least significant qubit, which would need $Z_{max}$; the figure's direction
    reproduces Eqs. 21-22 with $Z_{min}$.
    """
    for k in range(len(j) - 2, -1, -1):
        cx(j[k + 1], j[k])


def lad_dagger(j):
    """Inverse of :func:`lad`."""
    for k in range(len(j) - 1):
        cx(j[k + 1], j[k])


def z_min(p, q, conds=()):
    r"""$Z_{\min(p,q)}$ of $a^\dagger_p a_q$ (Fig. 5) on the branches that O_s accepts.

    There $j_p = 0$ and $j_q = 1$, so $Z_{\min(p,q)}$ is $-1$ iff $q < p$: a Z on the result of one comparison
    replaces the figure's controlled swaps and $SW\,Z\,SW^\dagger$. On rejected branches the phase differs from
    Fig. 5, which the block does not see.
    """
    with comparison(q, p) as smaller:
        z_if(conds, smaller)


def o_phi(pair, j, kind="adag_a", conds=()):
    r"""O_phi (Eq. 30, Fig. 5): the fermionic sign $(-1)^{j_{\min+1} + \dots + j_{\max-1}}$; registers unchanged.

    The last factor of Fig. 5, $Z_{\min(p,q)}$, is a fixed sign on the branches that O_s accepts: $+1$ for
    $a^\dagger_p a^\dagger_q$ ($j_p = j_q = 0$), $-1$ for $a_p a_q$ ($j_p = j_q = 1$), which the two-body table
    absorbs, and $-1$ iff $q < p$ for $a^\dagger_p a_q$ (:func:`z_min`).

    Parameters
    ----------
    pair : tuple[list[Qubit], list[Qubit]]
        The index registers $(p, q)$, each of $\lceil \log_2 n \rceil$ qubits.
    j : list[Qubit]
        The occupation string.
    kind : str, optional
        The operator: ``"adag_a"``, ``"adag_adag"`` or ``"a_a"``.
    conds : list[tuple[Qubit, int]], optional
        Conditions on the phase gates.

    Raises
    ------
    ValueError
        For an unknown ``kind``, fewer than two modes, mis-sized or overlapping registers.

    """
    p, q = pair
    _check_kind(kind)
    _check_indices(p, q, j)
    require_distinct(p, q, j)

    # The conditions are reduced once to one qubit, so that every phase gate below carries a single condition
    with single_control(conds) as active:
        conds = [] if active is None else [(active, 1)]

        # Eqs. 21-22: after the ladder, qubit k holds the parity of j_k, ..., j_{n-1}
        lad(j)

        # Fig. 5: a Z on the parities at p and at q gives the sign of the parity of j_min, ..., j_{max-1}
        sw_conjugate(p, j, lambda top: z_if(conds, top), method="gray_pt")
        sw_conjugate(q, j, lambda top: z_if(conds, top), method="gray_pt")

        lad_dagger(j)

        # Z_min(p,q) removes j_min from that parity; for the two-body kinds it is a fixed sign in the table
        if kind == "adag_a":
            z_min(p, q, conds)


def o_s(pair, j, ancillas, kind="adag_a", conds=()):
    r"""O_s (Eq. 29; Figs. 6a, 6b, 9): validate the occupations at $p, q$ and flip them.

    In: ``val`` $= |1\rangle$, ``a1`` $=$ ``a2`` $= |0\rangle$. Out on valid branches: ``val`` $= |0\rangle$, ``a1``,
    ``a2`` clean and $j$ flipped at $p$ and $q$. Rejected branches keep ``val`` $= |1\rangle$ and may leave ``a1``,
    ``a2`` set, as in the figures, so these are block-encoding ancillas rather than scratch.

    Parameters
    ----------
    pair : tuple[list[Qubit], list[Qubit]]
        The index registers $(p, q)$, each of $\lceil \log_2 n \rceil$ qubits.
    j : list[Qubit]
        The occupation string.
    ancillas : tuple[Qubit, Qubit, Qubit]
        ``(val, a1, a2)``: the validity flag and the two occupation copies.
    kind : str, optional
        The operator: ``"adag_a"`` needs $(j_p, j_q) = (0, 1)$, ``"adag_adag"`` $(0, 0)$, ``"a_a"`` $(1, 1)$.
    conds : list[tuple[Qubit, int]], optional
        Conditions on the core gates.

    Raises
    ------
    ValueError
        For an unknown ``kind``, fewer than two modes, mis-sized or overlapping registers.

    """
    p, q = pair
    val, a1, a2 = ancillas
    _check_kind(kind)
    _check_indices(p, q, j)
    require_distinct(p, q, j, [val, a1, a2])
    want_p, want_q = _KINDS[kind]

    with single_control(conds) as active:
        conds = [] if active is None else [(active, 1)]

        # Copy the two occupations: the cores only read the routed qubit
        sw_conjugate(p, j, lambda top: x_if([*conds, (top, 1)], a1), method="gray_pt")
        sw_conjugate(q, j, lambda top: x_if([*conds, (top, 1)], a2), method="gray_pt")

        # val drops to |0> where both copies hold the required occupations
        x_if([*conds, (a1, want_p), (a2, want_q)], val)

        # Flip them on valid branches: the cores change the routed qubit, so the swaps must be exact
        flip = [*conds, (val, 0)]
        sw_conjugate(p, j, lambda top: x_if(flip, top))
        sw_conjugate(q, j, lambda top: x_if(flip, top))

        # The final CNOTs of Figs. 6a and 9: on valid branches a1, a2 hold the known (want_p, want_q)
        if want_p or want_q:
            with single_control(flip) as valid:
                for wanted, qubit in ((want_p, a1), (want_q, a2)):
                    if wanted:
                        cx(valid, qubit)


def o_s_number(p, j, val, conds=()):
    r"""O_s for $n_p$ (Eq. 35, Fig. 7). In: ``val`` $= |1\rangle$. Out: ``val`` $= |0\rangle$ iff $j_p = 1$."""
    n = len(j)
    if n < MIN_MODES:
        raise ValueError(f"the oracles need at least {MIN_MODES} modes, got {n}")
    if len(p) != ceil_log2(n):
        raise ValueError(f"p needs {ceil_log2(n)} qubits for {n} modes, got {len(p)}")
    require_distinct(p, j, [val])

    # Route j_p up and let it toggle val
    sw_conjugate(p, j, lambda top: x_if([*conds, (top, 1)], val), method="gray_pt")


def oc_one_body(pair, j, ancillas, flag, conds=()):
    r"""O_C for $a^\dagger_p a_q$ including $p = q$ (Fig. 8: Select1 of Figs. 5, 6a and Select2 of Fig. 7).

    In: ``val`` $= |1\rangle$, ``a1`` $=$ ``a2`` $= |0\rangle$, ``flag`` $= [p = q]$. Out on valid branches: ``val``
    $= |0\rangle$, ancillas clean, $j$ = FLIP$(j; p, q)$ with the sign of Eq. 31. Fig. 11's caption gives
    flag $= 1$ iff $p \neq q$; Select1 (off-diagonal) runs on ``flag`` $= 0$ here, which is the same unitary.

    ``pair`` holds the index registers $(p, q)$ and ``ancillas`` the qubits ``(val, a1, a2)`` of :func:`o_s`.
    """
    p, q = pair
    val, a1, a2 = ancillas
    require_distinct(p, q, j, [val, a1, a2, flag])

    conds = list(conds)
    select1 = [*conds, (flag, 0)]  # p != q: hopping term
    select2 = [*conds, (flag, 1)]  # p = q: number operator

    # Select1: sign and validation of a^dag_p a_q (Figs. 5, 6a)
    o_phi(pair, j, kind="adag_a", conds=select1)
    o_s(pair, j, ancillas, kind="adag_a", conds=select1)

    # Select2: validation of n_p (Fig. 7)
    o_s_number(p, j, val, conds=select2)


def oc_two_body(labels, j, flags, anc, conds=()):
    r"""O_C for $a^\dagger_p a^\dagger_q a_r a_s$ with $p < q$, $r > s$ (Eq. 37, Fig. 10), up to a sign.

    O_phi and O_s on $(r, s)$, then on $(p, q)$. In: both validity flags $|1\rangle$, ``anc`` four clean qubits.
    Out on valid branches: both flags $|0\rangle$, ``anc`` clean, $j$ = FLIP$(j'; p, q)$ with sign
    $-(-1)^{d_{j';p,q} + d_{j;r,s}}$, since the $Z_{\min}$ of $a_r a_s$ is left to the table (:func:`o_phi`). The
    second stage tests $j'$ as in Fig. 10 (Eq. 38 tests $j$, which is right only for distinct indices).

    The figure's $p = q$ and $r = s$ controls are left out: their table entries are zero, so those labels do not
    reach the block. The result does not depend on the order within $(p, q)$ or within $(r, s)$.

    ``labels`` holds the index registers $(p, q, r, s)$ and ``flags`` the validity flags ``(val_rs, val_pq)``.
    """
    p, q, r, s = labels
    val_rs, val_pq = flags
    if len(anc) != TWO_BODY_ANCILLAS:
        raise ValueError(f"oc_two_body needs {TWO_BODY_ANCILLAS} ancillas, got {len(anc)}")
    require_distinct(p, q, r, s, j, [val_rs, val_pq], anc)
    conds = list(conds)

    # First stage: annihilate at r and s, i.e. a_r a_s
    o_phi((r, s), j, kind="a_a", conds=conds)
    o_s((r, s), j, (val_rs, anc[0], anc[1]), kind="a_a", conds=conds)

    # Second stage: create at p and q on the updated occupations j', i.e. a^dag_p a^dag_q
    o_phi((p, q), j, kind="adag_adag", conds=conds)
    o_s((p, q), j, (val_pq, anc[2], anc[3]), kind="adag_adag", conds=conds)
