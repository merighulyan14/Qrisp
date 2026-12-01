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

"""Tests for the block encodings of second-quantized Hamiltonians (BlockEncoding.from_second_quantized)."""

import numpy as np
import pytest

from qrisp import QuantumBool, QuantumFloat, QuantumVariable, control, cx, multi_measurement, ry, rz, x
from qrisp.block_encodings import BlockEncoding
from qrisp.block_encodings.constructors.second_quantized.sq_analysis import fermionic_coefficients
from qrisp.jasp import count_ops, terminal_sampling
from qrisp.operators import X, Z
from qrisp.operators.fermionic import a, c

TOLERANCE = 1e-5  # Qrisp's simulator works in single precision


def _matrix(operator, n):
    """Matrix of a FermionicOperator on n modes, mode k on bit k of the basis index."""
    # The matrix covers the modes up to the largest one of the operator; the remaining modes are idle
    big = operator.to_sparse_matrix().toarray()
    big = np.kron(big, np.eye(2**n // big.shape[0]))

    perm = [int(format(i, f"0{n}b")[::-1], 2) for i in range(2**n)]  # Qrisp's matrix puts mode 0 on the top bit
    return big[np.ix_(perm, perm)]


def _random_state(n, seed=20261125):
    rng = np.random.default_rng(seed)
    psi = rng.uniform(-1, 1, 2**n) + 1j * rng.uniform(-1, 1, 2**n)
    return psi / np.linalg.norm(psi)


def _apply_block(BE, psi, n, ctrl_value=None):
    """The operand amplitudes with every ancilla in |0> after the unitary on |0>|psi>, optionally controlled."""
    operand = QuantumVariable(n)
    operand.init_state(psi, method="qswitch")
    ancillas = BE.create_ancillas()
    fixed = {anc: anc.decoder(0) for anc in ancillas}  # the ancilla values to post-select on

    if ctrl_value is None:
        BE.unitary(*ancillas, operand)
    else:
        ctrl = QuantumBool()
        if ctrl_value:
            x(ctrl)
        with control(ctrl):
            BE.unitary(*ancillas, operand)
        fixed[ctrl] = bool(ctrl_value)

    # The amplitude of each operand value with every ancilla in |0>
    sv = operand.qs.statevector("function")
    return np.array([complex(sv({operand: operand.decoder(i), **fixed})) for i in range(2**n)])


def _check_block(BE, n):
    psi = _random_state(n)

    # The block holds H / alpha for the encoded H
    expected = _matrix(BE.encoded_operator, n) @ psi / BE.alpha
    assert np.allclose(_apply_block(BE, psi, n), expected, atol=TOLERANCE)


def _assert_rounded(BE, operator, one_step, two_step=None):
    """Each coefficient of ``BE.encoded_operator`` is a multiple of its step and within half a step of the original.

    ``one_step`` is the step of the one-body coefficients $h_{pq}$, ``two_step`` that of the two-body $h_{pqrs}$.
    """
    two_step = one_step if two_step is None else two_step
    h, coeffs, n = fermionic_coefficients(operator)
    h_enc, coeffs_enc, m = fermionic_coefficients(BE.encoded_operator)
    h_enc = np.pad(h_enc, (0, n - m))  # modes whose coefficients all round to zero drop out of encoded_operator

    # (encoded, exact, step) for every one- and two-body coefficient
    pairs = [(h_enc[p, q], h[p, q], one_step) for p in range(n) for q in range(n)]
    pairs += [(coeffs_enc.get(key, 0.0), coeffs.get(key, 0.0), two_step) for key in coeffs.keys() | coeffs_enc.keys()]

    for encoded, exact, step in pairs:
        assert np.isclose(encoded / step, round(encoded / step)), f"{encoded} is not a multiple of {step}"
        assert abs(encoded - exact) <= step / 2 + 1e-12, f"{encoded} is more than half a step {step} from {exact}"


ONE_BODY = 0.5 * (c(0) * a(1) + c(1) * a(0)) - 0.25 * c(2) * a(2) + 0.125 * (c(0) * a(2) + c(2) * a(0))
TWO_BODY = 0.375 * (c(0) * c(1) * a(2) * a(1) + c(1) * c(2) * a(1) * a(0)) + 0.5 * c(0) * c(2) * a(2) * a(0)
HOP = c(0) * a(1) + c(1) * a(0)
PAIR = c(0) * c(1) * a(1) * a(0)
MIXED = 0.5 * HOP + 0.25 * c(0) * a(0) - 0.75 * PAIR


@pytest.mark.parametrize("lam", [1, 2])
def test_from_second_quantized_one_body(lam):
    """A one-body operator on three modes (not a power of two), with coefficients off the grid."""
    BE = BlockEncoding.from_second_quantized(ONE_BODY, m_b=4, lam=lam)
    _check_block(BE, 3)
    _assert_rounded(BE, ONE_BODY, 0.5 / 7)  # c_max / (2^(m_b - 1) - 1)


def test_from_second_quantized_two_body():
    """A two-body operator on three modes, with coincident creation and annihilation indices."""
    BE = BlockEncoding.from_second_quantized(TWO_BODY, m_b=4)
    _check_block(BE, 3)
    _assert_rounded(BE, TWO_BODY, 0.5 / 7)  # c_max / (2^(m_b - 1) - 1)


def test_from_second_quantized_mixed():
    """An operator with one- and two-body terms."""
    BE = BlockEncoding.from_second_quantized(MIXED, m_b=6)
    _check_block(BE, 2)


def test_from_second_quantized_alpha_and_rounding():
    """The subnormalization of Eq. 64, and the encoded operator when every coefficient lies on the grid."""
    H = 0.875 * (c(0) * a(1) + c(1) * a(0)) + 0.25 * (c(0) * a(0) - c(2) * a(2))
    BE = BlockEncoding.from_second_quantized(H, m_b=4)

    # k = 2 label bits per index, scale = 0.875 * 8 / 7 = 1: alpha = 2^(2k) * scale
    assert np.isclose(BE.alpha, 16.0)
    # at scale 1 and m_b = 4 every coefficient is a multiple of 1/8, so the encoded operator is H itself
    assert np.allclose(_matrix(BE.encoded_operator, 3), _matrix(H, 3))

    # 0.3 is off the grid of multiples of 1/8 and is rounded to 0.25
    rounded = BlockEncoding.from_second_quantized(0.875 * (c(0) * a(1) + c(1) * a(0)) + 0.3 * c(0) * a(0), m_b=4)
    assert np.allclose(
        _matrix(rounded.encoded_operator, 2), _matrix(0.875 * (c(0) * a(1) + c(1) * a(0)) + 0.25 * c(0) * a(0), 2)
    )


def test_from_second_quantized_alpha_two_body():
    """Two-body coefficients are spread over four labels each, which divides the subnormalization by four."""
    H = 0.875 * c(0) * c(2) * a(2) * a(0) + 0.25 * (c(0) * c(1) * a(2) * a(1) + c(1) * c(2) * a(1) * a(0))
    BE = BlockEncoding.from_second_quantized(H, m_b=4)

    # k = 2, scale = 0.875 * 8 / 7 = 1: alpha = 2^(4k) * scale / 4, and every coefficient is a multiple of 1/8
    assert np.isclose(BE.alpha, 64.0)
    assert np.allclose(_matrix(BE.encoded_operator, 3), _matrix(H, 3))
    _check_block(BE, 3)


@pytest.mark.parametrize(
    ("one", "two", "share"),
    [
        (0.5, -0.75, 4),  # 0.75 / 4 > 0.5 / 2^(2k): no d is enough, so the widest spread
        (1.0, 0.5, 2),  # 0.5 / 2 <= 1 / 2^(2k)
        (1.0, 0.25, 1),  # 0.25 <= 1 / 2^(2k) already; spread over four labels it would round to 2 / 7
    ],
)
def test_from_second_quantized_alpha_mixed(one, two, share):
    """With one-body terms, a two-body coefficient is spread over the fewest orderings d that do not raise alpha."""
    H = one * HOP + two * PAIR
    BE = BlockEncoding.from_second_quantized(H, m_b=4)

    # k = 1: the tables hold h_pq / 2^(2k) and h_pqrs / d, and the scale s puts the larger on the top code 7 / 8
    s = max(one / 4, abs(two) / share) * 8 / 7
    assert np.isclose(BE.alpha, 2 * 16 * s)  # 2 * 2^(4k) * s (Eqs. 53-54)
    _assert_rounded(BE, H, one_step=4 * s / 8, two_step=share * s / 8)

    _check_block(BE, 2)


def test_from_second_quantized_consistent_with_from_operator():
    """The same operator, scaled by alpha, as BlockEncoding.from_operator (Jordan-Wigner signs agree)."""
    H = 0.875 * (c(0) * a(2) + c(2) * a(0)) + 0.5 * c(1) * a(1)
    psi = _random_state(3)

    ours = BlockEncoding.from_second_quantized(H, m_b=4)
    theirs = BlockEncoding.from_operator(H)

    # The blocks differ by their subnormalizations only
    assert np.allclose(
        ours.alpha * _apply_block(ours, psi, 3), theirs.alpha * _apply_block(theirs, psi, 3), atol=10 * TOLERANCE
    )


@pytest.mark.parametrize("ctrl_value", [0, 1])
@pytest.mark.parametrize(("operator", "n"), [(ONE_BODY, 3), (MIXED, 2)], ids=["one_body", "mixed"])
def test_from_second_quantized_controlled(operator, n, ctrl_value):
    """Under an active control the block encoding acts as usual, under an inactive one as the identity.

    In the mixed circuit the control, the selector and the p = q flag condition the one-body oracle together.
    """
    BE = BlockEncoding.from_second_quantized(operator, m_b=4)
    psi = _random_state(n)

    # An inactive control leaves the operand and the ancillas as they were
    expected = _matrix(BE.encoded_operator, n) @ psi / BE.alpha if ctrl_value else psi
    assert np.allclose(_apply_block(BE, psi, n, ctrl_value=ctrl_value), expected, atol=TOLERANCE)


@pytest.mark.parametrize(
    ("operator", "m_b"), [(0.5 * HOP + 0.25 * c(0) * a(0), 3), (MIXED, 2)], ids=["one_body", "mixed"]
)
def test_from_second_quantized_lam_table_size(operator, m_b):
    """A lookup with lam = 4, the size of a two-mode one-body table: SWAP-UP alone selects, SELECT has no bits.

    In the mixed circuit this lookup is conditioned on the selector.
    """
    BE = BlockEncoding.from_second_quantized(operator, m_b=m_b, lam=4)
    _check_block(BE, 2)


def test_from_second_quantized_untouched_modes():
    """Modes beyond those of the operator are left alone; up to the next power of two, alpha does not change."""
    BE = BlockEncoding.from_second_quantized(ONE_BODY, m_b=4, num_modes=4)

    # Three and four modes both need k = 2 label bits
    assert np.isclose(BE.alpha, BlockEncoding.from_second_quantized(ONE_BODY, m_b=4).alpha)
    _check_block(BE, 4)


@pytest.mark.parametrize(
    "operator",
    [
        a(1) * c(0) + a(0) * c(1),  # -(c0 a1 + c1 a0)
        c(0) * a(1) * c(1) * a(0),  # c0 a0 - c0 c1 a1 a0
    ],
    ids=["reordered", "anticommutator"],
)
def test_from_second_quantized_normal_ordering(operator):
    """Products written out of normal order keep the signs of the reordering and the delta terms of a_i c_i."""
    BE = BlockEncoding.from_second_quantized(operator, m_b=4)

    assert np.allclose(_matrix(BE.encoded_operator, 2), _matrix(operator, 2))
    _check_block(BE, 2)


def test_from_second_quantized_docstring_examples():
    """The values printed in the examples of the from_second_quantized docstring."""
    # The hopping term: alpha and the encoded operator
    H = 0.5 * (c(0) * a(1) + c(1) * a(0)) + 0.25 * c(0) * a(0)
    BE = BlockEncoding.from_second_quantized(H)
    assert np.isclose(BE.alpha, 2.064516129032258)
    assert np.allclose(_matrix(BE.encoded_operator, 2), _matrix(0.5 * HOP + 8 / 31 * c(0) * a(0), 2))

    # The hopping term applied to |10>, post-selected on the ancillas
    operand = QuantumVariable(2)
    x(operand[0])
    ancillas = BE.apply(operand)
    res = multi_measurement([operand, *ancillas])
    probs = {key[0]: p for key, p in res.items() if not any(key[1:])}

    # |<i|H|10>|^2 / alpha^2, printed as {'01': 0.0587, '10': 0.0156}
    assert probs.keys() == {"01", "10"}
    assert np.isclose(probs["01"], (0.5 / BE.alpha) ** 2, atol=TOLERANCE)
    assert np.isclose(probs["10"], (8 / 31 / BE.alpha) ** 2, atol=TOLERANCE)

    # The Hubbard dimer
    t, U = 1.0, 2.0
    hop = sum(c(2 * i + sigma) * a(2 * (1 - i) + sigma) for i in range(2) for sigma in range(2))
    interaction = sum(c(2 * i) * c(2 * i + 1) * a(2 * i + 1) * a(2 * i) for i in range(2))
    H = -t * hop + U * interaction
    BE = BlockEncoding.from_second_quantized(H, m_b=8)

    assert np.isclose(BE.alpha, 258.01574803149606)
    assert np.allclose(_matrix(BE.encoded_operator, 4), _matrix(-128 / 127 * hop + U * interaction, 4))
    assert np.isclose(BlockEncoding.from_operator(H).alpha, 6.0)


@pytest.mark.parametrize(
    "operator",
    [
        1.5 + c(0) * a(1) + c(1) * a(0),  # constant
        a(0) * c(0) + c(0) * a(1) + c(1) * a(0),  # constant after normal ordering: a0 c0 = 1 - c0 a0
        c(0) * c(1) + a(1) * a(0),  # not number conserving
        c(0) * c(1) * c(2) * a(2) * a(1) * a(0),  # three-body
        1j * c(0) * a(1) - 1j * c(1) * a(0),  # complex
        c(0) * a(1),  # not Hermitian
        0.5 * c(0) * c(1) * a(2) * a(1),  # not Hermitian, two-body
        c(0) * a(0),  # a single mode
    ],
)
def test_from_second_quantized_invalid_operator(operator):
    """Unsupported or invalid operators raise before anything is built."""
    with pytest.raises(ValueError):
        BlockEncoding.from_second_quantized(operator)


def test_from_second_quantized_invalid_input():
    """Wrong types, tuning parameters and mode counts raise."""
    with pytest.raises(TypeError):
        BlockEncoding.from_second_quantized(X(0) * X(1) + Z(0))  # a QubitOperator
    with pytest.raises(ValueError):
        BlockEncoding.from_second_quantized(ONE_BODY, m_b=1)  # no magnitude bit
    with pytest.raises(ValueError):
        BlockEncoding.from_second_quantized(ONE_BODY, lam=3)  # not a power of two
    with pytest.raises(ValueError):
        BlockEncoding.from_second_quantized(ONE_BODY, lam=32)  # more words than the 16 table entries
    with pytest.raises(ValueError):
        BlockEncoding.from_second_quantized(ONE_BODY, num_modes=2)  # the operator acts on mode 2


def test_from_second_quantized_operand_size():
    """The operand must hold one qubit per mode."""
    BE = BlockEncoding.from_second_quantized(ONE_BODY)

    with pytest.raises(ValueError):
        BE.apply(QuantumVariable(4))  # ONE_BODY acts on three modes


# Jasp. The simulator drops amplitudes below a threshold, which the deeper Jasp decomposition of the oracles makes
# visible at the 1e-5 level; a wrong sign or phase changes the interfering entries by orders of magnitude more.
JASP_RTOL, JASP_ATOL = 2e-2, 1e-5


def _jasp_prep(operand, n):
    """A complex superposition with interference between occupations, for static and Jasp mode alike."""
    for k in range(n):
        ry(0.4 + 0.7 * k, operand[k])
    cx(operand[0], operand[n - 1])
    rz(0.9, operand[n - 1])


def _jasp_block_probabilities(BE, n, ctrl_value=None):
    """Exact probabilities of the operand values with every ancilla in |0>, the unitary traced with Jasp."""

    @terminal_sampling
    def main():
        operand = QuantumFloat(n)
        _jasp_prep(operand, n)
        ancillas = BE.create_ancillas()
        if ctrl_value is None:
            BE.unitary(*ancillas, operand)
        else:
            ctrl = QuantumBool()
            if ctrl_value:
                x(ctrl)
            with control(ctrl):
                BE.unitary(*ancillas, operand)
        return operand, *ancillas

    # Keep the outcomes with every ancilla in |0>, by operand value
    probabilities = np.zeros(2**n)
    for key, p in main().items():
        if not any(key[1:]):
            probabilities[int(key[0])] += p
    return probabilities


def _jasp_psi(n):
    """The amplitudes that :func:`_jasp_prep` prepares, from a static simulation."""
    operand = QuantumFloat(n)
    _jasp_prep(operand, n)
    sv = operand.qs.statevector("function")
    return np.array([complex(sv({operand: i})) for i in range(2**n)])


@pytest.mark.parametrize(
    ("operator", "n", "kwargs"),
    [
        (ONE_BODY, 3, {"m_b": 4}),
        (ONE_BODY, 3, {"m_b": 4, "lam": 2}),
        (TWO_BODY, 3, {"m_b": 4}),
        (MIXED, 2, {}),
        (MIXED, 2, {"m_b": 2, "lam": 4}),
    ],
    ids=["one_body", "one_body_lam2", "two_body", "mixed", "mixed_lam4"],
)
def test_from_second_quantized_jasp(operator, n, kwargs):
    """The unitary traced with Jasp block-encodes the same operator as in static mode."""
    BE = BlockEncoding.from_second_quantized(operator, **kwargs)

    # |H psi / alpha|^2, from the matrix of the encoded operator
    expected = np.abs(_matrix(BE.encoded_operator, n) @ _jasp_psi(n) / BE.alpha) ** 2
    assert np.allclose(_jasp_block_probabilities(BE, n), expected, rtol=JASP_RTOL, atol=JASP_ATOL)


@pytest.mark.parametrize("ctrl_value", [0, 1])
@pytest.mark.parametrize(("operator", "n"), [(ONE_BODY, 3), (MIXED, 2)], ids=["one_body", "mixed"])
def test_from_second_quantized_jasp_controlled(operator, n, ctrl_value):
    """Controlled under Jasp: the custom control conditions the core gates, mixed control states included."""
    BE = BlockEncoding.from_second_quantized(operator, m_b=4)
    psi = _jasp_psi(n)

    # An inactive control leaves the operand and the ancillas as they were
    expected = np.abs(_matrix(BE.encoded_operator, n) @ psi / BE.alpha if ctrl_value else psi) ** 2
    got = _jasp_block_probabilities(BE, n, ctrl_value=ctrl_value)
    assert np.allclose(got, expected, rtol=JASP_RTOL, atol=JASP_ATOL)


@pytest.mark.parametrize(
    ("operator", "n"), [(0.5 * HOP + 0.25 * c(0) * a(0), 2), (MIXED, 2)], ids=["one_body", "mixed"]
)
def test_from_second_quantized_resources(operator, n):
    """BlockEncoding.resources traces the unitary with Jasp; the mixed circuit contains the two-body oracles too."""
    BE = BlockEncoding.from_second_quantized(operator)
    res = BE.resources(QuantumVariable(n))

    assert set(res) == {"gate counts", "depth", "qubits"}
    assert res["qubits"] >= n + sum(len(ancilla) for ancilla in BE.create_ancillas())  # operand and ancillas
    assert res["depth"] > 0
    assert sum(res["gate counts"].values()) > 0


def test_from_second_quantized_jasp_transformed():
    """Block encodings built from it, here by qubitization, can be traced with Jasp as well."""
    BE = BlockEncoding.from_second_quantized(0.5 * HOP + 0.25 * c(0) * a(0))

    def main(B):
        operand = QuantumVariable(2)
        B.unitary(*B.create_ancillas(), operand)
        return operand

    # Gate counts of the traced unitaries, with every measurement taken to give 0
    plain = count_ops(meas_behavior="0")(lambda: main(BE))()
    qubitized = count_ops(meas_behavior="0")(lambda: main(BE.qubitization()))()
    assert sum(qubitized.values()) > sum(plain.values()) > 0


def test_from_second_quantized_jasp_docstring_example():
    """The repeat-until-success example of the from_second_quantized docstring."""
    H = 0.5 * (c(0) * a(1) + c(1) * a(0)) + 0.25 * c(0) * a(0)
    BE = BlockEncoding.from_second_quantized(H)

    def operand_prep():
        operand = QuantumFloat(2)
        x(operand[0])
        return operand

    @terminal_sampling
    def main():
        return BE.apply_rus(operand_prep)()

    res = main()

    # H|10> normalized: 0.5 on mode 1 occupied (2), 8/31 on mode 0 occupied (1)
    norm = 0.5**2 + (8 / 31) ** 2
    assert res.keys() == {1, 2}
    assert np.isclose(res[2], 0.5**2 / norm, atol=1e-4)
    assert np.isclose(res[1], (8 / 31) ** 2 / norm, atol=1e-4)
