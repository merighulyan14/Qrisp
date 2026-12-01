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

"""Qubit registers of the second-quantized block encodings, in static mode and under :ref:`Jasp <jasp>` tracing.

The oracles are laid out by Python code over register widths that are known when the block encoding is built. They
therefore hold every register as a Python list of qubits. Under Jasp tracing a QuantumVariable has a traced size and
cannot be iterated, but indexing it with a Python integer gives a qubit, so :func:`qubit_list` works in both modes.
"""

from functools import reduce

from qrisp.jasp import check_for_tracing_mode
from qrisp.jasp.primitives import fuse_qb_array, slice_qb_array
from qrisp.jasp.tracing_logic import DynamicQubitArray


def qubit_list(register, size):
    """The first ``size`` qubits of ``register`` as a Python list; ``size`` is a Python integer."""
    return [register[i] for i in range(size)]


def as_register(qubits):
    """A list of qubits as one register, for primitives that need a quantum register rather than a list.

    In static mode this is the list itself. Under Jasp tracing a list of traced qubits is not recognized as quantum,
    e.g. by :func:`qrisp.q_switch` or :func:`qrisp.gidney_adder`, so the qubits are fused into a
    ``DynamicQubitArray``. Fusing only collects references: it applies no gates.
    """
    qubits = list(qubits)

    # In static mode a list of qubits is accepted as it is
    if not check_for_tracing_mode():
        return qubits

    if not qubits:
        raise ValueError("cannot build a register from no qubits")

    if len(qubits) == 1:
        # The fuse primitive takes two arguments: fuse the qubit with itself and keep one copy.
        return DynamicQubitArray(slice_qb_array(fuse_qb_array(qubits[0], qubits[0]), 0, 1))

    # Fuse the qubits pairwise, in order, into one array
    return DynamicQubitArray(reduce(fuse_qb_array, qubits))


def allocate(qtype, *args, like):
    """A new ``qtype(*args)``: in static mode in the session of the qubit ``like``; Jasp has a single session."""
    # Under Jasp there is one session, and a traced qubit does not refer to it
    if check_for_tracing_mode():
        return qtype(*args)
    return qtype(*args, qs=like.qs())
