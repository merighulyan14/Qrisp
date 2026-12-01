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

"""Builds a BlockEncoding of a second-quantized fermionic Hamiltonian from a FermionicOperator (arXiv:2510.08644)."""

import numpy as np

from qrisp.block_encodings.block_encoding_base import BlockEncoding
from qrisp.operators import FermionicOperator

from .sq_analysis import fermionic_coefficients
from .sq_full_space import mixed, one_body, two_body
from .sq_oracles import MIN_MODES


def build_from_second_quantized(  # noqa: PLR0913 -- public, keyword-callable API shape
    cls: type[BlockEncoding],
    O: FermionicOperator,  # noqa: E741 -- public, keyword-callable API name
    *,
    num_modes: int | None = None,
    m_b: int = 6,
    lam: int = 1,
    tol: float = 1e-12,
) -> BlockEncoding:
    r"""Constructs a :ref:`BlockEncoding` of a second-quantized fermionic Hamiltonian.

    Low-gate-count block encodings of one- and two-body fermionic Hamiltonians,
    specified in https://arxiv.org/abs/2510.08644.

    Unlike :meth:`~qrisp.block_encodings.BlockEncoding.from_operator`, which
    maps the operator to Pauli strings and block-encodes their linear
    combination, this constructor acts on the occupation-number representation
    directly: the coefficients are loaded from a table by a SELECT-SWAP lookup
    and turned into amplitudes by direct sampling, and sparse-access oracles
    apply the ladder operators with their fermionic signs.

    The operator is normal-ordered and split into its one- and two-body parts
    (see `Notes`). A one-body, two-body or mixed operator is encoded with the
    circuit of Fig. 15, Fig. 10 or Eqs. 53-54 of the paper, respectively.

    Parameters
    ----------
    cls : type[BlockEncoding]
        The class on which this constructor is invoked.
    O : FermionicOperator
        A Hermitian operator with real coefficients and number-conserving one-
        and two-body terms on at least two modes, e.g.
        ``O = c(0) * a(1) + c(1) * a(0) + 0.5 * c(0) * c(1) * a(1) * a(0)``.
    num_modes : int, optional
        Number of modes, i.e. the size of the operand.
        Defaults to the largest mode index of ``O`` plus one.
    m_b : int, optional
        Bits per coefficient: one sign bit and ``m_b - 1`` magnitude bits.
        Larger values encode ``O`` more accurately at the cost of more ancilla
        qubits and gates. Defaults to 6.
    lam : int, optional
        SELECT-SWAP parameter $\lambda$ of the coefficient lookup, a power of
        two. Larger values trade T gates for $\lambda \cdot$ ``m_b`` ancilla
        qubits; 1 gives a plain QROM. Defaults to 1.
    tol : float, optional
        The tolerance used to decide whether a coefficient is zero or real and
        whether the operator is Hermitian. Defaults to 1e-12.

    Returns
    -------
    BlockEncoding
        A BlockEncoding acting on an operand of ``num_modes`` qubits. Its
        attribute ``encoded_operator`` is the :ref:`FermionicOperator` that is
        block-encoded exactly: ``O`` with its coefficients rounded to ``m_b``
        bits.

    Raises
    ------
    TypeError
        If ``O`` is not a :ref:`FermionicOperator`.
    ValueError
        If ``O`` has a constant term, a term that is not a number-conserving
        one- or two-body product, a complex coefficient, is not Hermitian or
        acts on fewer than two modes, or if ``num_modes``, ``m_b`` or ``lam``
        is invalid.

    Notes
    -----
    **Supported operators.** After normal ordering, ``O`` must have the form

    .. math::

        H = \sum_{p,q} h_{pq} a^\dagger_p a_q
            + \sum_{p<q,\; r<s} h_{pqrs} a^\dagger_p a^\dagger_q a_r a_s

    with real coefficients, $h_{pq} = h_{qp}$ and $h_{pqrs} = h_{rspq}$.
    Not supported are:

    * constant terms, e.g. ``1.5``: add them to the result instead;
    * terms that change the particle number, e.g. ``c(0) * c(1)``;
    * three- or higher-body terms, e.g. ``c(0) * c(1) * c(2) * a(2) * a(1) * a(0)``;
    * complex coefficients.

    **Operand.** Qubit $k$ of the operand holds the occupation of mode $k$,
    and the fermionic signs follow the Jordan-Wigner convention, as for
    :meth:`~qrisp.block_encodings.BlockEncoding.from_operator`.

    **Subnormalization.** Let $n$ be the number of modes, $k = \lceil \log_2 n \rceil$
    and $s = c_{\max} \, 2^{m_b - 1} / (2^{m_b - 1} - 1)$, where $c_{\max}$ is
    the largest coefficient magnitude. Then

    * one-body operators: $\alpha = 2^{2k} s$ (Eq. 64);
    * two-body operators: $\alpha = 2^{4k} s / 4$;
    * operators with both: $\alpha = 2 \cdot 2^{4k} s$, where $c_{\max}$ is the
      larger of $\max |h_{pq}| / 2^{2k}$ and $\max |h_{pqrs}| / 4$ (Eqs. 53-54).

    $\alpha$ thus grows with the number of label states, whereas the $\alpha$ of
    :meth:`~qrisp.block_encodings.BlockEncoding.from_operator` is the 1-norm of
    the Pauli coefficients. For operators on few modes, or with few non-zero
    coefficients, ``from_operator`` can therefore have a much smaller $\alpha$.

    **Precision.** Each coefficient is rounded to a multiple of $s / 2^{m_b - 1}$,
    so the block encodes ``encoded_operator`` rather than ``O``. In an operator
    with both one- and two-body terms the two-body coefficients are rounded to
    multiples of $d \, s / 2^{m_b - 1}$ and the one-body coefficients to
    multiples of $2^{2k} s / 2^{m_b - 1}$, where $d$ is the smallest of 1, 2
    and 4 with $\max |h_{pqrs}| / d \leq \max |h_{pq}| / 2^{2k}$, and 4 if
    there is none.

    **Implementation.** The circuits follow the paper, with three corrections
    where the figures are not consistent as drawn: the $p = q$ flag follows the
    caption of Fig. 11, the second validation stage of the two-body oracle
    tests the updated occupation as in Fig. 10, and when two tables share one
    sampling (Eqs. 53-54) its final X is applied once, since one X per table
    as in Fig. 15 makes the idle table return $1 - r$. Four changes lower the
    cost:

    * the one-body coefficients come from one table, where Fig. 15 has one for
      the diagonal and one for the off-diagonal entries;
    * $Z_{\min(p,q)}$ of Fig. 5 is a fixed sign wherever the label is valid:
      a phase on one comparison for $a^\dagger_p a_q$, and a sign in the table
      for the two-body terms;
    * the two-body oracle has no $p = q$ and $r = s$ controls, since those
      labels have zero coefficients;
    * each two-body coefficient is spread over the four orderings of $(p, q)$
      and $(r, s)$, which divides $\alpha$ by four at the same precision; with
      one-body terms, over only as many as lower $\alpha$ ($d$ above).

    The lookup and the controlled operations use :func:`~qrisp.q_switch`,
    controlled swaps and :func:`~qrisp.mcx`, so the T count is higher than
    with the logical-AND constructions the paper assumes.

    A controlled application of the unitary, e.g. inside a
    :ref:`ControlEnvironment`, conditions only the core gates.

    **Jasp.** The unitary works in static mode and under :ref:`Jasp <jasp>`
    tracing, so :meth:`~qrisp.block_encodings.BlockEncoding.apply_rus`,
    :meth:`~qrisp.block_encodings.BlockEncoding.resources` and the
    transformations of the block encoding can be used. Under Jasp the size of
    the operand is not checked: it must have ``num_modes`` qubits. The
    attribute ``encoded_operator`` is not available on a block encoding that
    was passed into a traced function.

    Examples
    --------
    A hopping term between two modes:

    ::

        from qrisp import QuantumVariable, multi_measurement, x
        from qrisp.block_encodings import BlockEncoding
        from qrisp.operators.fermionic import a, c

        H = 0.5 * (c(0) * a(1) + c(1) * a(0)) + 0.25 * c(0) * a(0)
        BE = BlockEncoding.from_second_quantized(H)

        print(BE.alpha)
        # 2.064516129032258

        print(BE.encoded_operator)
        # 0.258064516129032*c0*a0 + 0.5*c0*a1 + 0.5*c1*a0

    With the default ``m_b=6`` the coefficients are multiples of $0.5 / 31$,
    the largest one divided by $2^{m_b - 1} - 1$, so $0.25$ is encoded as $0.258$.

    Apply it to the state with mode 0 occupied and post-select the ancillas on
    $|0\rangle$:

    ::

        operand = QuantumVariable(2)
        x(operand[0])
        ancillas = BE.apply(operand)

        res = multi_measurement([operand, *ancillas])
        print({key[0]: round(p, 4) for key, p in res.items() if not any(key[1:])})
        # {'01': 0.0587, '10': 0.0156}

    The probabilities are $|\langle i | H | 10 \rangle|^2 / \alpha^2$ for the
    encoded $H$.

    A Hubbard dimer with both one- and two-body terms, with mode
    $2 \cdot \text{site} + \text{spin}$:

    ::

        t, U = 1.0, 2.0
        hop = sum(c(2 * i + sigma) * a(2 * (1 - i) + sigma) for i in range(2) for sigma in range(2))
        interaction = sum(c(2 * i) * c(2 * i + 1) * a(2 * i + 1) * a(2 * i) for i in range(2))
        H = -t * hop + U * interaction

        BE = BlockEncoding.from_second_quantized(H, m_b=8)
        print(BE.alpha)
        # 258.01574803149606

        print(BE.encoded_operator)
        # -1.00787401574803*c0*a2 - 2.0*c0*c1*a0*a1 - 1.00787401574803*c1*a3
        # - 1.00787401574803*c2*a0 - 2.0*c2*c3*a2*a3 - 1.00787401574803*c3*a1

    The hopping amplitudes share the word range with the interaction after a
    division by $2^{2k} = 16$, the interaction after a division by four, which
    costs the hopping amplitudes two bits of precision. For an operator this
    small, ``BlockEncoding.from_operator(H).alpha`` is 6.

    With :ref:`Jasp <jasp>`, apply the hopping example by repeat-until-success
    and estimate its resources:

    ::

        from qrisp import QuantumFloat
        from qrisp.jasp import terminal_sampling

        H = 0.5 * (c(0) * a(1) + c(1) * a(0)) + 0.25 * c(0) * a(0)
        BE = BlockEncoding.from_second_quantized(H)

        def operand_prep():
            operand = QuantumFloat(2)
            x(operand[0])
            return operand

        @terminal_sampling
        def main():
            return BE.apply_rus(operand_prep)()

        print({k: round(p, 4) for k, p in main().items()})
        # {2.0: 0.7896, 1.0: 0.2104}

        print(BE.resources(QuantumFloat(2)))
        # {'gate counts': {...}, 'depth': ..., 'qubits': ...}

    The state is $H |10\rangle$ normalized: mode 1 occupied (2) with probability
    $0.5^2 / (0.5^2 + 0.258^2)$.

    """
    # The one-body coefficients h_pq and the two-body coefficients h_pqrs of Eq. 2
    h, coeffs, n = fermionic_coefficients(O, num_modes=num_modes, tol=tol)
    if n < MIN_MODES:
        raise ValueError(f"the operator must act on at least {MIN_MODES} modes, got {n}")

    # The circuit for the terms present: one-body (Fig. 15), two-body (Fig. 10) or both (Eqs. 53-54)
    if not coeffs:
        return one_body(h, m_b=m_b, lam=lam, cls=cls)
    if not np.any(np.abs(h) > tol):
        return two_body(coeffs, n, m_b=m_b, lam=lam, cls=cls)
    return mixed(h, coeffs, m_b=m_b, lam=lam, cls=cls)
