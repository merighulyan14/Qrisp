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

r"""Conditioned gates and comparisons shared by the oracles of the second-quantized block encodings.

A condition list ``conds`` holds ``(qubit, state)`` pairs: a gate acts where every qubit is in its state. Only the
core gates of an oracle carry conditions; the compute/uncompute pairs around them stay unconditioned. Registers are
Python lists of qubits (:mod:`.sq_registers`).

Under :ref:`Jasp <jasp>` tracing, :func:`qrisp.mcz` and the Gidney methods of :func:`qrisp.mcx` do not apply the
control state as in static mode, so there the controls that must be $|0\rangle$ are flipped by X gates instead.
"""

from contextlib import contextmanager

from qrisp.alg_primitives.arithmetic.adders.gidney_adder import gidney_adder
from qrisp.core import QuantumVariable
from qrisp.core.gate_application_functions import cx, cz, h, mcx, mcz, x, z
from qrisp.environments import conjugate, invert
from qrisp.jasp import check_for_tracing_mode
from qrisp.qtypes import QuantumBool, QuantumFloat

from .sq_qrom import swap_up
from .sq_registers import allocate, as_register, qubit_list

_PAIR = 2  # a logical AND takes two controls


def ceil_log2(value):
    r"""Smallest $k$ with $2^k \geq$ ``value`` (0 for 1)."""
    if not isinstance(value, int) or value < 1:
        raise ValueError(f"ceil_log2 expects a positive integer, got {value!r}")
    return (value - 1).bit_length()


def _state(conds):
    return "".join(str(int(state)) for _, state in conds)


def _flip_zeros(conds):
    r"""X on every condition qubit that must be $|0\rangle$: between two calls, every condition requires $|1\rangle$."""
    for qubit, state in conds:
        if not int(state):
            x(qubit)


def x_if(conds, target):
    """X on ``target`` under ``conds``, with :func:`qrisp.mcx`."""
    conds = list(conds)

    # Without conditions a plain X
    if not conds:
        x(target)
        return

    mcx([qubit for qubit, _ in conds], target, ctrl_state=_state(conds))


def z_if(conds, target):
    """Z on ``target`` under ``conds``, with :func:`qrisp.mcz`; under Jasp tracing with a CZ or H-MCX-H."""
    conds = list(conds)

    # Without conditions a plain Z
    if not conds:
        z(target)
        return

    # Static mode: MCZ with the control state, the target as one more control in |1>
    if not check_for_tracing_mode():
        mcz([*(qubit for qubit, _ in conds), target], ctrl_state=_state(conds) + "1")
        return

    # Jasp: every condition turned into a |1> condition, then CZ or H-MCX-H
    _flip_zeros(conds)
    if len(conds) == 1:
        cz(conds[0][0], target)
    else:
        h(target)
        mcx([qubit for qubit, _ in conds], target)
        h(target)
    _flip_zeros(conds)


@contextmanager
def single_control(conds):
    r"""Reduce ``conds`` to one qubit that is $|1\rangle$ where they hold (``None`` without conditions).

    Two conditions are combined by a Gidney logical AND, which is uncomputed by measurement; more conditions by
    :func:`qrisp.mcx` into a clean qubit, applied again on exit. Everything conditioned on the yielded qubit then
    carries a single condition.
    """
    conds = list(conds)

    # No conditions: nothing to control on
    if not conds:
        yield None
        return

    qubits, state = [qubit for qubit, _ in conds], _state(conds)

    # One condition: the qubit itself, flipped while it must be |0>
    if len(qubits) == 1:
        if state == "0":
            x(qubits[0])
        yield qubits[0]
        if state == "0":
            x(qubits[0])
        return

    anc = allocate(QuantumBool, like=qubits[0])

    if len(qubits) != _PAIR:
        # More than two conditions: MCX into the clean qubit, applied again on exit
        mcx(qubits, anc[0], ctrl_state=state, method="auto")
        yield anc[0]
        mcx(qubits, anc[0], ctrl_state=state, method="auto")

    elif not check_for_tracing_mode():
        # Two conditions in static mode: Gidney logical AND with the control state, uncomputed by measurement
        mcx(qubits, anc[0], ctrl_state=state, method="gidney")
        yield anc[0]
        mcx(qubits, anc[0], ctrl_state=state, method="gidney_inv")

    else:
        # Two conditions under Jasp: the same AND, with the |0> conditions flipped by X around each call
        _flip_zeros(conds)
        mcx(qubits, anc[0], method="gidney")
        _flip_zeros(conds)
        yield anc[0]
        _flip_zeros(conds)
        mcx(qubits, anc[0], method="gidney_inv")
        _flip_zeros(conds)

    anc.delete()


def sw_conjugate(addr, data, core, method="exact"):
    r"""$SW(addr)\,core\,SW(addr)^\dagger$ (arXiv:2510.08644, Eq. 33): ``core`` acts on the routed entry ``data[0]``.

    ``method="gray_pt"`` is valid only for a core that is diagonal on the routed entry, see :func:`.sq_qrom.swap_up`.
    """
    # Route data[addr] to data[0], apply the core there and route it back
    with conjugate(swap_up)(addr, data, method=method):
        core(data[0])


def _subtract_into(b, register):
    """``register -= b`` with the inverse of :func:`qrisp.gidney_adder`; both are lists of qubits."""
    # gidney_adder needs registers, not lists of traced qubits
    with invert():
        gidney_adder(as_register(b), as_register(register))


@contextmanager
def comparison(a, b):
    r"""Yield a qubit holding $[a < b]$ (unsigned, equal widths); everything is uncomputed on exit.

    The comparison of :func:`qrisp.uint_lt`: $(a, c) \mathrel{-}= b$ on ``a`` extended by a clean carry $c$ leaves
    $c = [a < b]$. ``a`` holds $a - b$ inside the block, so the block must not use it.
    """
    if len(a) != len(b):
        raise ValueError(f"comparison needs equal widths, got {len(a)} and {len(b)}")

    # The extra top bit of a: it borrows, i.e. becomes |1>, exactly when a < b
    carry = allocate(QuantumFloat, 1, like=a[0])

    # Subtract, hand out the carry and add b back on exit
    with conjugate(_subtract_into, allocation_management=False)(b, [*a, carry[0]]):
        yield carry[0]

    carry.delete()


def less_than(a, b, target, conds=()):
    """Toggle ``target`` iff $a < b$ (unsigned, equal widths) under ``conds``."""
    conds = list(conds)
    require_distinct(list(a) + list(b), [target, *(qubit for qubit, _ in conds)])

    with comparison(a, b) as smaller:
        x_if([*conds, (smaller, 1)], target)


def eq_flag(p, q, flag, conds=()):
    r"""Toggle ``flag`` iff $p = q$ under ``conds`` (the $p \stackrel{?}{=} q$ test of arXiv:2510.08644, Fig. 11).

    XORs ``p`` and ``q`` into a scratch register, tests it for zero and uncomputes it.
    """
    if len(p) != len(q):
        raise ValueError(f"eq_flag needs equal widths, got {len(p)} and {len(q)}")

    work = allocate(QuantumVariable, len(p), like=p[0])
    work_qubits = qubit_list(work, len(p))

    # work = p XOR q
    for a, w in zip(p, work_qubits):
        cx(a, w)
    for b, w in zip(q, work_qubits):
        cx(b, w)

    # p = q exactly where work is all zeros
    x_if([*conds, *((w, 0) for w in work_qubits)], flag)

    # Uncompute work
    for b, w in zip(q, work_qubits):
        cx(b, w)
    for a, w in zip(p, work_qubits):
        cx(a, w)

    work.delete()


def require_distinct(*registers):
    """Raise ``ValueError`` if two of the registers share a qubit."""
    seen = {}  # id of a qubit -> index of the first register that holds it
    for index, register in enumerate(registers):
        for qubit in register:
            if id(qubit) in seen and seen[id(qubit)] != index:
                raise ValueError(f"registers {seen[id(qubit)]} and {index} overlap on qubit {qubit}")
            seen[id(qubit)] = index
