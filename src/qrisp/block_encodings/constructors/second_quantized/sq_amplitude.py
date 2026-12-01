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

"""Amplitude oracle O_A of arXiv:2510.08644 (Secs. IV.A-C): coefficient words, data lookup O_B, direct sampling O_S."""

from dataclasses import dataclass, field

from qrisp.core.gate_application_functions import h
from qrisp.environments import conjugate
from qrisp.qtypes import QuantumBool, QuantumFloat

from .sq_gates import less_than, require_distinct, single_control, x_if, z_if
from .sq_qrom import select_swap

MIN_WORD_BITS = 2  # a coefficient word holds a sign and at least one magnitude bit


def encode_coefficients(values, m_b, scale=None):
    r"""Sign-magnitude words for O_B (Sec. IV.B): bit 0 is the sign, bits 1.. the magnitude, little-endian.

    Parameters
    ----------
    values : list[float]
        The coefficients, one per table entry.
    m_b : int
        Word length, at least 2 (sign plus magnitude).
    scale : float, optional
        Value of the full magnitude range. The default maps the largest $|v|$ to the top code
        $(2^{m_b-1}-1)/2^{m_b-1}$, since $1$ cannot be represented with $m_b - 1$ magnitude bits.

    Returns
    -------
    words : list[int]
        The encoded words.
    scale : float
        The scale used.
    quantized : list[float]
        The coefficient each word encodes.

    Raises
    ------
    ValueError
        If ``m_b < 2``, ``scale`` is not positive, or a value exceeds the largest amplitude at the given scale.

    """
    if m_b < MIN_WORD_BITS:
        raise ValueError(f"m_b must be at least 2 (sign plus magnitude), got {m_b}")

    full = 1 << (m_b - 1)  # magnitude codes 0, ..., full - 1 stand for 0, ..., (full - 1) / full of the scale
    values = [float(v) for v in values]

    # By default the largest magnitude lands exactly on the top code
    largest = max((abs(v) for v in values), default=0.0)
    if scale is None:
        scale = largest * full / (full - 1) if largest > 0 else 1.0
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}")

    words, quantized = [], []
    for v in values:
        # Round the magnitude to the nearest code
        magnitude = int(round(abs(v) / scale * full))

        # Values that round up past the top code are clamped to it, if they are within half a step
        if magnitude >= full:
            if abs(v) / scale > (full - 1) / full + 0.5 / full:
                raise ValueError(f"coefficient {v} exceeds the largest amplitude {(full - 1) / full} at scale {scale}")
            magnitude = full - 1

        # Sign bit 0, magnitude above it; a zero magnitude keeps the sign positive
        sign = 1 if v < 0 and magnitude else 0
        words.append(sign | (magnitude << 1))
        quantized.append((-1 if sign else 1) * magnitude / full * scale)

    return words, scale, quantized


def o_b(addr, words, table, conds=(), swap_method="exact"):
    r"""O_B (Eq. 43, Fig. 13): load the word $b_{addr}$ into ``words[0]``; the other words hold garbage.

    SELECT-SWAP with $\lambda$ = ``len(words)``. Uncomputed by :func:`qrisp.invert`, or as the compute part of a
    :func:`qrisp.conjugate`. ``conds`` condition the SELECT only.
    """
    # The conditions are reduced to one qubit, which conditions the SELECT
    with single_control(conds) as ctrl:
        select_swap(addr, words, table, swap_method=swap_method, ctrl=ctrl)


def sampling_core(word, i_reg, flag, conds=()):
    r"""Direct sampling (Fig. 14) without the flag's final X: ``flag`` becomes $|1\rangle$ where $i < b_1$.

    In: ``word`` $= |b\rangle$, ``i_reg`` $= |0\rangle$, ``flag`` $= |0\rangle$. Followed by one X on the flag this is
    Eq. 52: amplitude $r_b$ on $|0\rangle|0\rangle$. Without that X an idle sampling with $b = 0$ is the identity,
    which lets two tables share one flag. ``conds`` condition the sign and the comparison.
    """
    if len(word) != len(i_reg) + 1:
        raise ValueError(f"sampling: word has {len(word)} bits, needs len(i_reg) + 1 = {len(i_reg) + 1}")
    require_distinct(word, i_reg, [flag])

    # The sign bit becomes a phase
    z_if(conds, word[0])

    # Superpose i, mark i < b_1 (the magnitude) on the flag and undo the superposition: after the final X of o_a,
    # |0>|0> has amplitude b_1 / 2^(m_b - 1)
    h(list(i_reg))
    less_than(i_reg, word[1:], flag, conds)
    h(list(i_reg))


@dataclass
class LookupSpec:
    """One data table of O_A: address qubits, encoded words, SELECT-SWAP parameter and conditions."""

    addr: list
    table: list
    lam: int
    conds: list = field(default_factory=list)


@dataclass
class AmplitudeRegisters:
    r"""Work registers of O_A: $\lambda_{max}$ words of $m_b$ qubits, the sampling register and the sampling flag.

    The words and the sampling register are lists of qubits, the flag is a qubit.
    """

    words: list
    i_reg: list
    flag: object

    @staticmethod
    def templates(m_b, lam_max):
        """The block-encoding ancillas as ``(name, size, template)`` triples in a fixed order."""
        words = [(f"w{r}", m_b, QuantumFloat(m_b).template()) for r in range(lam_max)]
        i_samp = ("i_samp", m_b - 1, QuantumFloat(m_b - 1).template())  # one bit per magnitude bit
        samp = ("samp", 1, QuantumBool().template())  # the sampling flag
        return [*words, i_samp, samp]

    @classmethod
    def bind(cls, registers, lam_max):
        """The registers from a map of names to qubit lists, laid out by :meth:`templates`."""
        return cls(
            words=[registers[f"w{r}"] for r in range(lam_max)],
            i_reg=registers["i_samp"],
            flag=registers["samp"][0],
        )


def o_a(specs, registers, conds=()):
    r"""O_A (Eq. 42): for each table a lookup, the sampling and the uncompute; then one X on the flag.

    In: addresses in superposition, ``registers`` clean. Out: amplitude $r_l$ on $|0\rangle|0\rangle$, words clean.
    Fig. 15 draws two sampling blocks with Eq. 49's polarity, so the idle block would see $b = 0$ and flip the flag,
    returning $1 - r$; the X is therefore applied once, after all blocks.

    Parameters
    ----------
    specs : list[LookupSpec]
        The tables; tables with disjoint conditions share the words and the sampling registers.
    registers : AmplitudeRegisters
        The work registers.
    conds : list[tuple[Qubit, int]], optional
        Conditions of a controlled block encoding. They reach the sampling and the final X only, since each lookup
        is undone.

    """
    for spec in specs:
        if spec.lam > len(registers.words):
            raise ValueError(f"lookup lambda {spec.lam} exceeds the {len(registers.words)} allocated words")
        words = registers.words[: spec.lam]

        # Load the word, sample it, unload it. The sampling only reads the loaded word, so the phase-tolerant swaps
        # are exact here.
        with conjugate(o_b)(spec.addr, words, spec.table, spec.conds, swap_method="gray_pt"):
            sampling_core(words[0], registers.i_reg, registers.flag, conds)

    # Eq. 52: one X for all tables, so that an idle table leaves the flag alone
    x_if(conds, registers.flag)
