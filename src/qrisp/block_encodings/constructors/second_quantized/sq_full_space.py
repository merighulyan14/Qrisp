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

r"""Full-Fock-space block encodings of arXiv:2510.08644 (Sec. V): one-body, two-body and both (Eqs. 53-54).

Every construction takes the coefficients of Eq. 2,

.. math::

    H = \sum_{p,q} h_{pq} a^\dagger_p a_q + \sum_{p<q,\, r<s} h_{pqrs} a^\dagger_p a^\dagger_q a_r a_s,

and returns a block encoding on an operand of $n$ qubits, mode $k$ on qubit $k$.
"""

import numpy as np

from qrisp.block_encodings.block_encoding_base import BlockEncoding
from qrisp.core.gate_application_functions import h
from qrisp.environments import custom_control
from qrisp.jasp import check_for_tracing_mode
from qrisp.operators.fermionic import a, c
from qrisp.qtypes import QuantumBool, QuantumFloat

from .sq_amplitude import MIN_WORD_BITS, AmplitudeRegisters, LookupSpec, encode_coefficients, o_a
from .sq_gates import ceil_log2, eq_flag, x_if
from .sq_oracles import TWO_BODY_ANCILLAS, oc_one_body, oc_two_body
from .sq_registers import qubit_list


def _check_tuning(m_b, lam, table_size):
    r"""Word length $m_b \geq 2$ and SELECT-SWAP parameter $\lambda$ a power of two in $[1, L]$."""
    if not isinstance(m_b, int) or m_b < MIN_WORD_BITS:
        raise ValueError(f"m_b must be an integer >= {MIN_WORD_BITS}, got {m_b!r}")
    if not isinstance(lam, int) or lam < 1 or lam & (lam - 1) or lam > table_size:
        raise ValueError(f"lam must be a power of two in [1, {table_size}], got {lam!r}")


def _flags(*names):
    return [(name, 1, QuantumBool().template()) for name in names]


def _labels(k, *names):
    return [(name, k, QuantumFloat(k).template()) for name in names]


def _one_body_operator(h_matrix):
    r"""$\sum_{pq} h_{pq} a^\dagger_p a_q$ as a ``FermionicOperator``; zero entries are dropped."""
    n = h_matrix.shape[0]
    operator = 0
    for p in range(n):
        for q in range(n):
            if h_matrix[p, q] != 0:
                operator = operator + float(h_matrix[p, q]) * c(p) * a(q)
    return operator


def _two_body_operator(coeffs):
    r"""$\sum h_{pqrs} a^\dagger_p a^\dagger_q a_r a_s$ as a ``FermionicOperator``; zero entries are dropped."""
    operator = 0
    for (p, q, r, s), value in coeffs.items():
        if value != 0:
            operator = operator + float(value) * c(p) * c(q) * a(r) * a(s)
    return operator


def _make_block_encoding(cls, alpha, layout, body, n):
    r"""A ``cls`` block encoding with subnormalization $\alpha$ whose unitary runs ``body`` on an $n$-mode operand.

    ``layout`` lists the ancilla registers as ``(name, size, template)`` triples; ``body(registers, j, ctrl)``
    receives them by name and the operand ``j``, all as lists of qubits, and the control qubit of a controlled
    application, if any. The unitary is a :func:`qrisp.custom_control` function, so a controlled application only
    conditions the core gates.

    The register sizes are Python integers fixed here, so the unitary can also be traced with :ref:`Jasp <jasp>`,
    where the size of a QuantumVariable is a traced value. The operand size can then not be checked.
    """
    names = [name for name, _, _ in layout]
    sizes = [size for _, size, _ in layout]

    def unitary(*args, ctrl=None):
        # The ancillas come in the order of the layout, the operand last
        *ancillas, j = args

        # Only in static mode is the operand size a Python integer
        if not check_for_tracing_mode() and len(j) != n:
            raise ValueError(f"the operand must have one qubit per mode ({n}), got {len(j)}")

        # Every register as a Python list of qubits, with the sizes fixed above
        registers = {name: qubit_list(anc, size) for name, size, anc in zip(names, sizes, ancillas)}
        body(registers, qubit_list(j, n), ctrl)

    return cls(alpha, [template for _, _, template in layout], custom_control(unitary), num_ops=1)


def _one_body_table(h_matrix, m_b):
    """One table over the addresses $p + 2^k q$, diagonal included; the quantized $h$ and the scale."""
    n = h_matrix.shape[0]
    side = 1 << ceil_log2(n)

    # Entry p + 2^k q holds h_pq; the labels of absent modes keep a zero coefficient
    values = np.zeros(side * side)
    for p in range(n):
        for q in range(n):
            values[p + side * q] = h_matrix[p, q]
    words, scale, quant = encode_coefficients(values, m_b)

    # The coefficients that the words encode, back as a matrix
    h_quant = np.zeros((n, n))
    for p in range(n):
        for q in range(n):
            h_quant[p, q] = quant[p + side * q]

    return words, h_quant, scale


def one_body(h_matrix, m_b=6, lam=1, cls=BlockEncoding):
    r"""Block-encode $H = \sum_{pq} h_{pq} a^\dagger_p a_q$ on the full Fock space (Fig. 15).

    Uniform superpositions over the labels $p, q$, the amplitude oracle O_A with the coefficient table and the
    sparsity oracle O_C, which validates the label and applies $a^\dagger_p a_q$ with its sign. Fig. 15 loads the
    diagonal and the off-diagonal entries from two tables selected by the flag $[p = q]$; one table over all labels
    holds the same words with a single lookup, and the flag only selects the part of O_C.

    Parameters
    ----------
    h_matrix : numpy.ndarray
        Real symmetric $n \times n$ coefficients, $n \geq 2$.
    m_b : int, optional
        Bits per coefficient word (sign plus $m_b - 1$ magnitude bits). The default is 6.
    lam : int, optional
        SELECT-SWAP parameter $\lambda$, a power of two. The default is 1.
    cls : type[BlockEncoding], optional
        The class to construct.

    Returns
    -------
    BlockEncoding
        $\alpha = 2^{2 \lceil \log_2 n \rceil} s$ (Eq. 64), where the scale $s$ maps the largest $|h_{pq}|$ to the
        top code; ``encoded_operator`` is $H$ with the coefficients rounded to $m_b$ bits.

    """
    n = h_matrix.shape[0]
    k = ceil_log2(n)  # bits per label
    side = 1 << k  # label values per index
    _check_tuning(m_b, lam, side * side)

    words, h_quant, scale = _one_body_table(h_matrix, m_b)

    # Ancillas: the labels p, q, the p = q flag, the qubits of O_s and the work registers of O_A
    layout = [*_labels(k, "p", "q"), *_flags("flag", "val", "a1", "a2"), *AmplitudeRegisters.templates(m_b, lam)]

    def body(registers, j, ctrl):
        p, q = registers["p"], registers["q"]
        flag, val, a1, a2 = (registers[name][0] for name in ("flag", "val", "a1", "a2"))
        amplitude = AmplitudeRegisters.bind(registers, lam)
        conds = [] if ctrl is None else [(ctrl, 1)]  # a controlled application conditions the core gates only

        # Uniform superposition over the labels p, q
        h(p)
        h(q)

        # flag = [p = q] selects the part of O_C (Fig. 11)
        eq_flag(p, q, flag)

        # O_A: the amplitude of h_pq from the table
        o_a([LookupSpec(addr=list(p) + list(q), table=words, lam=lam)], amplitude, conds=conds)

        # O_C: val starts in |1> and drops to |0> on valid labels
        x_if(conds, val)
        oc_one_body((p, q), j, (val, a1, a2), flag, conds)

        # Uncompute the flag and undo the superposition
        eq_flag(p, q, flag)
        h(q)
        h(p)

    be = _make_block_encoding(cls, side * side * scale, layout, body, n)
    be.encoded_operator = _one_body_operator(h_quant)
    return be


SHARES = (4, 2, 1)  # the numbers of label orderings a two-body coefficient can be spread over


def _two_body_table(coeffs, m_b, side, scale=None, share=4):
    r"""Table over the labels $(p, q, r', s')$, each coefficient spread over ``share`` orderings of its index pairs.

    Eq. 36 has $r' > s'$ where Eq. 2 has $r < s$, so the label $(p, q, s, r)$ carries the $-1$ of exchanging $r$
    and $s$; the $-1$ that :func:`.sq_oracles.o_phi` leaves to the table cancels it. O_C does not depend on the
    order within $(p, q)$ or within $(r', s')$, so labels that differ only in these orders add up: with
    ``share=4`` each of the four orderings holds a quarter of the coefficient, and the same codes then need a
    quarter of the scale; ``share=2`` spreads it over the two orderings of $(p, q)$, ``share=1`` not at all.
    """
    if share not in SHARES:
        raise ValueError(f"share must be one of {SHARES}, got {share!r}")

    # Address p + 2^k q + 2^(2k) r' + 2^(3k) s'; the first `share` orderings each hold 1 / share of the coefficient
    values = np.zeros(side**4)
    for (p, q, r, s), value in coeffs.items():
        for first, second, third, fourth in [(p, q, s, r), (q, p, s, r), (p, q, r, s), (q, p, r, s)][:share]:
            values[first + side * second + side**2 * third + side**3 * fourth] = float(value) / share
    words, scale, quant = encode_coefficients(values, m_b, scale=scale)

    # The coefficients that the words encode: share times the entry of the ordering (p, q, s, r)
    quantized = {(p, q, r, s): share * quant[p + side * q + side**2 * s + side**3 * r] for p, q, r, s in coeffs}

    return words, scale, quantized


def two_body(coeffs, n, m_b=6, lam=1, cls=BlockEncoding):
    r"""Block-encode $H = \sum_{p<q,\, r<s} h_{pqrs} a^\dagger_p a^\dagger_q a_r a_s$ on the full Fock space.

    Fig. 10's two-body O_C with the amplitude oracle O_A over the four labels. The table spreads each coefficient
    over the four orderings of $(p, q)$ and $(r, s)$, which divides $\alpha$ by four at the same precision.

    Parameters
    ----------
    coeffs : dict
        $\{(p, q, r, s): h_{pqrs}\}$ with $p < q$, $r < s$ and real values.
    n : int
        Number of modes, $n \geq 2$.
    m_b, lam, cls :
        As in :func:`one_body`.

    Returns
    -------
    BlockEncoding
        $\alpha = 2^{4 \lceil \log_2 n \rceil} s$ for the scale $s$ of the table; ``encoded_operator`` holds the
        rounded coefficients.

    """
    k = ceil_log2(n)  # bits per label
    side = 1 << k  # label values per index
    _check_tuning(m_b, lam, side**4)

    words, scale, quantized = _two_body_table(coeffs, m_b, side)

    # Ancillas: the labels p, q, r, s, the validity flags of both O_s stages, their copies and the O_A registers
    layout = [
        *_labels(k, "p", "q", "r", "s"),
        *_flags("v1", "v2"),
        ("anc", TWO_BODY_ANCILLAS, QuantumFloat(TWO_BODY_ANCILLAS).template()),
        *AmplitudeRegisters.templates(m_b, lam),
    ]

    def body(registers, j, ctrl):
        labels = [registers[name] for name in ("p", "q", "r", "s")]
        v1, v2 = registers["v1"][0], registers["v2"][0]
        amplitude = AmplitudeRegisters.bind(registers, lam)
        conds = [] if ctrl is None else [(ctrl, 1)]  # a controlled application conditions the core gates only

        # Uniform superposition over the labels p, q, r, s
        for register in labels:
            h(register)

        # O_A: the amplitude of h_pqrs from the table over all four labels
        addr = [qubit for register in labels for qubit in register]
        o_a([LookupSpec(addr=addr, table=words, lam=lam)], amplitude, conds=conds)

        # O_C (Fig. 10): both validity flags start in |1> and drop to |0> on valid labels
        x_if(conds, v1)
        x_if(conds, v2)
        oc_two_body(labels, j, (v1, v2), registers["anc"], conds)

        # Undo the superposition
        for register in reversed(labels):
            h(register)

    be = _make_block_encoding(cls, side**4 * scale, layout, body, n)
    be.encoded_operator = _two_body_operator(quantized)
    return be


def mixed(h_matrix, coeffs, m_b=6, lam=1, cls=BlockEncoding):
    r"""Block-encode Eq. 2 with both one- and two-body terms as a two-term LCU (Eqs. 53-54).

    A selector qubit picks the one- or the two-body branch. The idle label registers of the one-body branch give a
    factor 1 rather than $1/N$, so its table carries an extra $2^{-2k}$: both branches then share one scale $s$ and
    $\alpha = 2 \cdot 2^{4k} s$. The two-body table spreads each coefficient over $d$ orderings of its index pairs
    (:func:`two_body`): $d$ is the smallest of 1, 2 and 4 with $\max |h_{pqrs}| / d \leq \max |h_{pq}| / 2^{2k}$,
    and 4 if there is none. $s$ is then as small as with $d = 4$, and the two-body coefficients are rounded as
    finely as that scale allows. The one-body coefficients have $2k - \log_2 d$ bits less precision than the
    two-body ones.

    Parameters
    ----------
    h_matrix : numpy.ndarray
        Real symmetric one-body coefficients.
    coeffs : dict
        Two-body coefficients as in :func:`two_body`.
    m_b, lam, cls :
        As in :func:`one_body`.

    Returns
    -------
    BlockEncoding
        $\alpha = 2 \cdot 2^{4 \lceil \log_2 n \rceil} s$.

    """
    n = h_matrix.shape[0]
    k = ceil_log2(n)  # bits per label
    side = 1 << k  # label values per index
    _check_tuning(m_b, lam, side**4)

    # The one-body entries shrink by 2^(2k), since the idle labels r, s give a factor 1 rather than 1/N
    rescaled = h_matrix / (side * side)
    one_max = float(np.max(np.abs(rescaled)))
    two_max = max((abs(float(v)) for v in coeffs.values()), default=0.0)

    # Spread the two-body coefficients over the fewest orderings that bring them within the one-body range
    share = next((d for d in reversed(SHARES) if two_max / d <= one_max), max(SHARES))

    # One scale for both tables: the larger maximum goes to the top code
    largest = max(one_max, two_max / share)
    full = 1 << (m_b - 1)
    scale = largest * full / (full - 1) if largest > 0 else 1.0

    # Both tables at that scale; the one-body table is addressed by p, q only
    one_values = np.zeros(side * side)
    for p in range(n):
        for q in range(n):
            one_values[p + side * q] = rescaled[p, q]
    one_words, _, one_quant = encode_coefficients(one_values, m_b, scale=scale)
    two_words, _, quantized = _two_body_table(coeffs, m_b, side, scale=scale, share=share)

    # The one-body coefficients that the words encode, scaled back by 2^(2k)
    h_quant = np.zeros((n, n))
    for p in range(n):
        for q in range(n):
            h_quant[p, q] = one_quant[p + side * q] * side * side

    # Ancillas: the labels, the selector, the p = q flag, the validity flags, the O_s copies and the O_A registers
    layout = [
        *_labels(k, "p", "q", "r", "s"),
        *_flags("sel", "flag", "v1", "v2"),
        ("anc", TWO_BODY_ANCILLAS, QuantumFloat(TWO_BODY_ANCILLAS).template()),
        *AmplitudeRegisters.templates(m_b, lam),
    ]

    def body(registers, j, ctrl):
        p, q, r, s = (registers[name] for name in ("p", "q", "r", "s"))
        sel, flag, v1, v2 = (registers[name][0] for name in ("sel", "flag", "v1", "v2"))
        anc = registers["anc"]
        amplitude = AmplitudeRegisters.bind(registers, lam)
        conds = [] if ctrl is None else [(ctrl, 1)]  # a controlled application conditions the core gates only

        # The selector picks the one-body (sel = 0) or the two-body branch (sel = 1)
        h(sel)

        # Uniform superposition over all four labels; the one-body branch leaves r, s idle
        labels = [p, q, r, s]
        for register in labels:
            h(register)

        # flag = [p = q] for the one-body oracle
        eq_flag(p, q, flag)

        # O_A: the selector picks the table; both share the words and the sampling
        specs = [
            LookupSpec(addr=list(p) + list(q), table=one_words, lam=min(lam, side * side), conds=[(sel, 0)]),
            LookupSpec(
                addr=[qubit for register in labels for qubit in register], table=two_words, lam=lam, conds=[(sel, 1)]
            ),
        ]
        o_a(specs, amplitude, conds=conds)

        # O_C of the selected branch: v1 is val of the one-body and val_rs of the two-body oracle
        x_if(conds, v1)
        x_if([*conds, (sel, 1)], v2)  # the one-body branch does not use v2
        oc_one_body((p, q), j, (v1, anc[0], anc[1]), flag, [*conds, (sel, 0)])
        oc_two_body(labels, j, (v1, v2), anc, [*conds, (sel, 1)])

        # Uncompute the flag and undo the superpositions
        eq_flag(p, q, flag)
        for register in reversed(labels):
            h(register)
        h(sel)

    be = _make_block_encoding(cls, 2 * side**4 * scale, layout, body, n)
    be.encoded_operator = _one_body_operator(h_quant) + _two_body_operator(quantized)
    return be
