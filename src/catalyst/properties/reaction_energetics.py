"""Composition-balanced, zero-pressure DFT pathway energetics (eV/atom).

Requires NumPy and SciPy. Structures may be ASE Atoms objects or any objects
implementing get_chemical_symbols() and len(). Parent comes first.
Positive pathway energy means decomposition into the selected products is
energetically favorable. No finite-temperature or global stability claim.
"""
from collections import Counter
import numpy as np
from scipy.optimize import linprog


def get_structure_stoichiometry(atoms):
    symbols = atoms.get_chemical_symbols()
    if not symbols:
        raise ValueError("Empty structure.")
    counts = Counter(symbols)
    return [[el, n / len(symbols)] for el, n in sorted(counts.items())]


def _composition(group):
    result = {}
    for el, fraction in group:
        if el in result:
            raise ValueError(f"Duplicate element: {el}")
        f = float(fraction)
        if not np.isfinite(f) or f < 0:
            raise ValueError("Invalid atomic fraction.")
        result[el] = f
    if not np.isclose(sum(result.values()), 1., rtol=0, atol=1e-10):
        raise ValueError("Atomic fractions must sum to one.")
    return result


def check_num_elements(main_group, other_groups):
    parent = {el for el, f in _composition(main_group).items() if f > 0}
    products = set().union(*({el for el, f in _composition(g).items() if f > 0}
                             for g in other_groups))
    return int(bool(parent) and products == parent)


def _matrix(main_group, other_groups):
    parent = _composition(main_group)
    products = [_composition(g) for g in other_groups]
    if not products:
        raise ValueError("At least one product phase is required.")
    elements = sorted(set(parent).union(*(set(g) for g in products)))
    x = np.array([parent.get(el, 0.) for el in elements])
    X = np.array([[g.get(el, 0.) for g in products] for el in elements])
    return elements, x, X


def _lp(c, **kwargs):
    return linprog(c, method="highs", options={"primal_feasibility_tolerance": 1e-9,
                    "dual_feasibility_tolerance": 1e-9}, **kwargs)


def solve_phase_weights(main_group, other_groups, *, weights=None,
                        atol=1e-8, min_weight=1e-8):
    """Find nonnegative atomic phase fractions for an exactly balanced pathway.

    atol is a numerical residual tolerance, not a chemical mismatch allowance.
    Explicit weights must balance; ambiguous solutions require explicit weights.
    Zero-weight products are rejected: they do not belong to the stated pathway.
    """
    if not (0 < atol <= 1e-6) or not (0 < min_weight < 1):
        raise ValueError("Use a small positive numerical tolerance and min_weight in (0,1).")
    _, x, X = _matrix(main_group, other_groups)
    m = X.shape[1]
    A = np.vstack((X, np.ones(m)))
    b = np.r_[x, 1.]
    bounds = [(0., 1.)] * m
    if weights is None:
        args = dict(A_eq=A, b_eq=b, bounds=bounds)
        result = _lp(np.zeros(m), **args)
        if not result.success:
            raise ValueError(f"No balanced solution found: {result.message}")
        w = result.x
        # A rank-deficient system may still have a unique feasible solution.
        # Test feasible ranges explicitly instead of arbitrarily picking weights.
        if np.linalg.matrix_rank(A) < m:
            for j in range(m):
                c = np.eye(m)[j]
                lo = _lp(c, **args)
                hi = _lp(-c, **args)
                if not (lo.success and hi.success):
                    raise ValueError("Could not establish phase-weight uniqueness.")
                if hi.x[j] - lo.x[j] > atol:
                    raise ValueError("Non-unique phase weights; supply a balanced explicit weights vector.")
    else:
        w = np.asarray(weights, dtype=float)
    if w.shape != (m,) or not np.all(np.isfinite(w)):
        raise ValueError(f"Expected {m} finite phase weights.")
    if np.any(w < min_weight):
        raise ValueError("A product has zero/negative/negligible weight; remove it and redefine the pathway.")
    residual = A @ w - b
    if np.max(np.abs(residual)) > atol:
        raise ValueError(f"Reaction not balanced: max residual {np.max(np.abs(residual)):.3g}")
    return w


def check_stoichiometry(main_group, other_groups, *, weights=None, atol=1e-8):
    """Return 1 if some balanced mixture exists with every listed product present.

    Unlike the old delta=0.2 heuristic, this tests elemental conservation.
    A feasible but non-unique mixture still needs explicit weights for an energy.
    """
    if not (0 < atol <= 1e-6):
        raise ValueError("atol must be a small positive numerical tolerance.")
    if weights is not None:
        try:
            solve_phase_weights(main_group, other_groups, weights=weights, atol=atol)
        except ValueError:
            return 0
        return 1
    _, x, X = _matrix(main_group, other_groups)
    m = X.shape[1]
    # Maximize the minimum phase weight, testing existence of a mixture in
    # which all listed phases participate, even when weights are non-unique.
    result = _lp(np.r_[np.zeros(m), -1.],
                 A_eq=np.c_[np.vstack((X, np.ones(m))), np.zeros(len(x)+1)],
                 b_eq=np.r_[x, 1.], A_ub=np.c_[-np.eye(m), np.ones(m)],
                 b_ub=np.zeros(m), bounds=[(0., 1.)] * (m+1))
    return int(result.success and result.x[-1] >= 1e-8
               and np.max(np.abs(X @ result.x[:m] - x)) <= atol
               and abs(np.sum(result.x[:m])-1.) <= atol)


def audit_equal_weights(structures):
    """Composition mismatch in the legacy equal-product-weight convention."""
    groups = [get_structure_stoichiometry(s) for s in structures]
    elements, x, X = _matrix(groups[0], groups[1:])
    residual = x - X.mean(axis=1)
    return {"residual_by_element": dict(zip(elements, residual.tolist())),
            "max_element_error": float(np.max(np.abs(residual))),
            "total_absolute_error": float(np.sum(np.abs(residual)))}


def calc_reaction_enthalpy(energies, structures, *, energy_basis="total",
                           n_systems=None, weights=None, atol=1e-8,
                           return_details=False):
    """Return parent minus balanced products, in eV/atom.

    energies: parent first, then products, in the same order as structures.
    energy_basis: 'total' (eV per simulated cell) or 'per_atom' (eV/atom).
    n_systems: optional consistency check, including the parent.
    weights: optional explicit atomic fractions of the products (not cell counts).
    """
    structures = list(structures)
    E = np.asarray(list(energies), dtype=float)
    n = np.array([len(s) for s in structures], dtype=int)
    if E.ndim != 1 or len(E) != len(n) or len(n) < 2:
        raise ValueError("Supply one energy and structure per phase, parent first.")
    if n_systems is not None and n_systems != len(n):
        raise ValueError("n_systems must match the number of supplied structures.")
    if np.any(n <= 0) or not np.all(np.isfinite(E)):
        raise ValueError("Invalid energies or empty structure.")
    if energy_basis == "total":
        e = E / n
    elif energy_basis == "per_atom":
        e = E.copy()
    else:
        raise ValueError("energy_basis must be 'total' or 'per_atom'.")
    groups = [get_structure_stoichiometry(s) for s in structures]
    w = solve_phase_weights(groups[0], groups[1:], weights=weights, atol=atol)
    elements, x, X = _matrix(groups[0], groups[1:])
    product_e = float(w @ e[1:])
    delta = float(e[0] - product_e)
    if not return_details:
        return delta
    return {"pathway_energy_eV_per_atom": delta,
            "reaction_energy_eV_per_atom": -delta,
            "atom_counts": n.tolist(), "input_energy_basis": energy_basis,
            "energy_per_atom": e.tolist(), "phase_weights": w.tolist(),
            "weighted_product_energy_eV_per_atom": product_e,
            "composition_residual": dict(zip(elements, (x-X@w).tolist())),
            "product_cell_coefficients_per_parent_cell": (w*n[0]/n[1:]).tolist()}
