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

"""Normal-orders a FermionicOperator and extracts the one- and two-body coefficients of arXiv:2510.08644, Eq. 2."""

import numpy as np

from qrisp.operators import FermionicOperator

_MAX_BODY = 2  # one- and two-body terms


def _normal_order(ops):
    """Normal-order a product of ladder operators, given as ``(mode, is_creation)`` in written order.

    Returns ``{(creations, annihilations): sign}`` with both index tuples ascending; products with a repeated
    operator vanish.
    """
    out = {}
    stack = [(1, list(ops))]  # (sign, product) pairs still to be ordered

    while stack:
        sign, term = stack.pop()

        # Find an annihilator directly left of a creator and anticommute it: a_i c_j = delta_ij - c_j a_i
        for k in range(len(term) - 1):
            (i, ci), (j, cj) = term[k], term[k + 1]
            if not ci and cj:
                swapped = term[:k] + [term[k + 1], term[k]] + term[k + 2 :]
                stack.append((-sign, swapped))
                if i == j:
                    stack.append((sign, term[:k] + term[k + 2 :]))
                break
        else:
            # Normal ordered: all creators left of all annihilators
            creators = [mode for mode, is_creation in term if is_creation]
            annihilators = [mode for mode, is_creation in term if not is_creation]

            # A repeated creator or annihilator squares to zero
            if len(set(creators)) < len(creators) or len(set(annihilators)) < len(annihilators):
                continue

            for group in (creators, annihilators):  # sort each group, one sign per transposition
                for first in range(len(group)):
                    for second in range(len(group) - 1 - first):
                        if group[second] > group[second + 1]:
                            group[second], group[second + 1] = group[second + 1], group[second]
                            sign = -sign
            key = (tuple(creators), tuple(annihilators))
            out[key] = out.get(key, 0) + sign

    return out


def fermionic_coefficients(operator: FermionicOperator, num_modes: int | None = None, tol: float = 1e-12):
    r"""The coefficients of a :ref:`FermionicOperator` in the form of arXiv:2510.08644, Eq. 2.

    After normal ordering,

    .. math::

        H = \sum_{p,q} h_{pq} a^\dagger_p a_q + \sum_{p<q,\, r<s} h_{pqrs} a^\dagger_p a^\dagger_q a_r a_s.

    Parameters
    ----------
    operator : FermionicOperator
        The operator $H$.
    num_modes : int, optional
        Number of modes. The default is the largest mode index plus one.
    tol : float, optional
        Tolerance for zero coefficients, imaginary parts and the Hermiticity check. The default is 1e-12.

    Returns
    -------
    h : numpy.ndarray
        The real symmetric one-body coefficients $h_{pq}$.
    coeffs : dict
        The two-body coefficients $\{(p, q, r, s): h_{pqrs}\}$ with $p < q$ and $r < s$.
    num_modes : int
        The number of modes.

    Raises
    ------
    TypeError
        If ``operator`` is not a :ref:`FermionicOperator`.
    ValueError
        For a constant term, terms that are not one- or two-body number-conserving products, complex
        coefficients, a non-Hermitian operator, or a mode that does not fit in ``num_modes``.

    """
    if not isinstance(operator, FermionicOperator):
        raise TypeError(f"expected a FermionicOperator, got {type(operator).__name__}")

    # Normal-order every term and collect the coefficients of equal products
    collected = {}
    for term, coefficient in operator.terms_dict.items():
        written = list(reversed(term.ladder_list))  # the term stores the product right to left
        for key, sign in _normal_order(written).items():
            collected[key] = collected.get(key, 0) + sign * complex(coefficient)
    collected = {key: value for key, value in collected.items() if abs(value) > tol}

    # The number of modes: given, or the largest mode index plus one
    modes = [mode for creators, annihilators in collected for mode in (*creators, *annihilators)]
    n = num_modes if num_modes is not None else (max(modes) + 1 if modes else 0)
    if modes and max(modes) >= n:
        raise ValueError(f"mode {max(modes)} does not fit in num_modes={n}")

    # Sort the products into h_pq and h_pqrs, rejecting everything else
    h = np.zeros((n, n))
    coeffs = {}
    for (creators, annihilators), complex_value in collected.items():
        if abs(complex_value.imag) > tol:
            raise ValueError(
                f"only real coefficients are supported, got {complex_value} for c{creators} a{annihilators}"
            )
        value = complex_value.real

        if not creators and not annihilators:
            raise ValueError(f"constant term {value}: add it to the result instead (it shifts the spectrum)")
        if len(creators) != len(annihilators) or len(creators) > _MAX_BODY:
            raise ValueError(
                f"only number-conserving one- and two-body terms are supported, got c{creators} a{annihilators}"
            )

        if len(creators) == 1:
            h[creators[0], annihilators[0]] += value
        else:
            key = (*creators, *annihilators)
            coeffs[key] = coeffs.get(key, 0.0) + value

    # Hermitian: h_pq = h_qp and h_pqrs = h_rspq
    one_asym = float(np.max(np.abs(h - h.T))) if n else 0.0
    two_asym = max((abs(value - coeffs.get((r, s, p, q), 0.0)) for (p, q, r, s), value in coeffs.items()), default=0.0)
    if max(one_asym, two_asym) > tol:
        raise ValueError(
            f"the operator is not Hermitian: largest violation {max(one_asym, two_asym)} (tolerance {tol})"
        )
    return h, coeffs, n
