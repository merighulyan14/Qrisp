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

"""SELECT-SWAP data lookup and the SWAP-UP network, on :func:`qrisp.q_switch` and controlled swaps.

Private to the second-quantized block encodings. Registers are Python lists of qubits (:mod:`.sq_registers`).
"""

import math

from qrisp.core.gate_application_functions import cx, swap, x
from qrisp.environments import control, invert
from qrisp.jasp import q_switch

from .sq_registers import as_register

SWAP_METHODS = ("exact", "gray_pt")


def _xor_constant(value, register, ctrl=None):
    """``register ^= value``, bit $k$ of ``value`` on ``register[k]``, optionally conditioned on ``ctrl``."""
    for bit, qubit in enumerate(register):
        # Only the set bits of the classical value need a gate
        if (value >> bit) & 1:
            if ctrl is None:
                x(qubit)
            else:
                cx(ctrl, qubit)


def _demux_in_place(addr, data, ctrl_method):
    """Move ``data[0]`` to position ``addr`` by controlled swaps, for lists of qubits or of registers.

    The in-place :func:`qrisp.demux`, with the same gates, written for lists: :func:`qrisp.demux` compares its
    entries by ``hash``, which fails for traced qubits under :ref:`Jasp <jasp>` on Python 3.13.
    """
    # Nothing left to route
    if not addr or len(data) <= 1:
        return

    # The top address bit selects between the lower and the upper half of the entries
    half = 1 << (len(addr) - 1)

    # If it is set, move the entry from the start of the lower half to the start of the upper half
    if len(data) > half:
        with control(addr[-1], ctrl_method=ctrl_method):
            swap(data[0], data[half])

    # Route within each half with the remaining, lower address bits
    _demux_in_place(addr[:-1], data[:half], ctrl_method)
    _demux_in_place(addr[:-1], data[half:], ctrl_method)


def swap_up(addr, data, method="exact"):
    r"""Route ``data[addr]`` to ``data[0]``: the SWAP-UP network $SW$ of arXiv:2510.08644, Eq. 33.

    The inverse of an in-place :func:`qrisp.demux`. ``data`` is a list of equally sized registers, or a register
    whose qubits are routed one by one; the other entries end up permuted.

    Parameters
    ----------
    addr : list[Qubit]
        The address, little-endian.
    data : list[list[Qubit]] or list[Qubit]
        The entries to route.
    method : str, optional
        ``"exact"`` (default) uses exact controlled swaps. ``"gray_pt"`` uses phase-tolerant ones, whose relative
        phases cancel against $SW^\dagger$ only if the operation in between is diagonal on the routed entry: it
        may read ``data[0]``, apply Z to it or control other qubits on it, but must not flip it.

    Raises
    ------
    ValueError
        For an unknown ``method``, or an address too narrow to reach every entry.

    """
    if method not in SWAP_METHODS:
        raise ValueError(f"swap method must be one of {SWAP_METHODS}, got {method!r}")
    if len(data) > 2 ** len(addr):
        raise ValueError(f"{len(addr)} address qubits cannot reach {len(data)} entries")

    ctrl_method = None if method == "exact" else "gray_pt"

    # Moving data[0] to data[addr] and inverting it brings data[addr] to data[0]
    with invert():
        _demux_in_place(list(addr), list(data), ctrl_method)


def select_swap(addr, words, table, swap_method="exact", ctrl=None):
    r"""Load ``table[addr]`` into ``words[0]`` by SELECT-SWAP, with $\lambda$ = ``len(words)`` words per SELECT.

    SELECT, a :func:`qrisp.q_switch` over the high address bits, XORs the $\lambda$ consecutive words of the
    addressed column into ``words``; SWAP-UP on the low $\log_2 \lambda$ bits then moves the addressed word to
    ``words[0]`` (Low, Kliuchnikov and Schaeffer, arXiv:1812.00954). $\lambda = 1$ is a plain QROM. The other words
    hold garbage, which the inverse of the same call clears.

    Parameters
    ----------
    addr : list[Qubit]
        The address, little-endian; the low $\log_2 \lambda$ qubits drive the swaps.
    words : list[list[Qubit]]
        $\lambda$ registers of equal width $m$, all in $|0\rangle$; $\lambda$ a power of two, at most
        $2^{|addr|}$.
    table : list[int]
        The $L \leq 2^{|addr|}$ words of $m$ bits; bit $k$ of a word goes to qubit $k$ of the register.
    swap_method : str, optional
        Passed to :func:`swap_up`. ``"gray_pt"`` is valid only if the lookup is uncomputed after operations that
        are diagonal on ``words[0]``, e.g. reading it. The default is ``"exact"``.
    ctrl : Qubit, optional
        Qubit conditioning the lookup; only SELECT is conditioned.

    Raises
    ------
    ValueError
        If $\lambda$ is not a power of two in $[1, 2^{|addr|}]$, the words differ in width, or the table does not
        fit.

    """
    words = list(words)
    lam = len(words)
    if lam < 1 or lam & (lam - 1) or lam > 1 << len(addr):
        raise ValueError(f"the number of words lambda must be a power of two in [1, {1 << len(addr)}], got {lam}")

    width = len(words[0])
    if any(len(word) != width for word in words):
        raise ValueError("all words must have the same width")

    table = list(table)
    if len(table) > 1 << len(addr):
        raise ValueError(f"table of {len(table)} entries exceeds the address range {1 << len(addr)}")
    if any(not isinstance(entry, int) or entry < 0 or entry >= 1 << width for entry in table):
        raise ValueError(f"table entries must be integers in [0, 2**{width})")

    # The low address bits pick a word within a column, the high bits pick the column
    low_bits = lam.bit_length() - 1
    low, high = list(addr)[:low_bits], list(addr)[low_bits:]
    columns = math.ceil(len(table) / lam)

    # Branch c of SELECT writes the lam words of column c, one per register
    def column(c):
        def load(*registers):
            for row, register in enumerate(registers):
                if c * lam + row < len(table):
                    _xor_constant(table[c * lam + row], register)

        return load

    # SELECT over the high bits; without high bits there is a single column, loaded directly
    if columns and high:
        branches = [column(c) for c in range(columns)]
        index = as_register(high)  # q_switch needs a register, not a list of traced qubits
        if ctrl is None:
            q_switch(index, branches, *words)
        else:
            with control(ctrl):
                q_switch(index, branches, *words)
    elif columns:
        for row, word in enumerate(words):
            if row < len(table):
                _xor_constant(table[row], word, ctrl)

    # SWAP-UP over the low bits moves the addressed word to words[0]
    if low_bits:
        swap_up(low, words, method=swap_method)
