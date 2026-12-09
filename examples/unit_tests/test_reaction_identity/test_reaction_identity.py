"""Native Catalyst 2.3 integration tests. Run in your existing Catalyst venv."""
import io
import numpy as np
import pytest
import torch
from ase import Atoms
from torch_geometric.loader import DataLoader
from catalyst.graph.alignnd import alignnd, realignnd, backfill_realignnd_constituent_gids
from catalyst.properties.chemical_properties import (
    calc_reaction_enthalpy, calc_balanced_reaction_enthalpy,
    check_stoichiometry, check_balanced_stoichiometry,
    get_structure_stoichiometry,
)


def structures():
    def make(symbols):
        atoms = Atoms(symbols, cell=[30., 30., 30.], pbc=False)
        atoms.set_positions([[i * 1.2, 0., 0.] for i in range(len(atoms))])
        return atoms
    return make('Co2Mo2'), make('Co3'), make('Mo5'), make('Mo4')


@pytest.mark.parametrize('equivariant', [False, True])
@pytest.mark.parametrize('angles', [False, True])
def test_identity_and_batch(equivariant, angles):
    h, a, b, c = structures()
    opts = dict(neighbor_params=[2.6, -1], all_elements=['Co','Mo'],
                include_angs=angles, include_equivariant_fields=equivariant,
                store_atoms=False)
    s = alignnd(h, **opts)
    r = realignnd([h,a,b], **opts)
    t = realignnd([a,h,c,b], **opts)
    r2 = realignnd([h,b,a], **opts)
    assert s.graph_gid == r.constituent_gids[0] == t.constituent_gids[1]
    assert s.structure_gid == r.constituent_structure_gids[0] == t.constituent_structure_gids[1]
    assert r.gid != r2.gid
    assert getattr(r, 'atoms', None) is None
    assert r.atm_amounts.tolist() == [4,7,12]
    changed = alignnd(h, **{**opts, 'neighbor_params':[3.9,-1]})
    assert changed.structure_gid == s.structure_gid
    assert changed.graph_gid != s.graph_gid
    legacy_gid = r.gid
    backfill_realignnd_constituent_gids(r, [h,a,b])
    assert r.gid == legacy_gid
    f = io.BytesIO()
    torch.save(r, f)
    f.seek(0)
    restored = torch.load(f, weights_only=False)
    assert restored.constituent_gids == r.constituent_gids
    # Separate P1 and P2 batches, as in the manuscript. Variable-size
    # constituent cells already have separate batching constraints in graph.py.
    batch = next(iter(DataLoader([r,r2], batch_size=2, follow_batch=['x_atm','x_bnd'])))
    recovered = batch.to_data_list()
    assert recovered[0].constituent_gids == r.constituent_gids
    assert recovered[1].constituent_structure_gids == r2.constituent_structure_gids
    assert torch.equal(recovered[0].edge_index_G, r.edge_index_G)


def test_energetics():
    h,a,b,_ = structures()
    # 4, 3 and 5 atoms; energies per atom -7, -8 and -6.5 eV.
    out = calc_balanced_reaction_enthalpy([-28.,-24.,-32.5], [h,a,b], energy_basis='total', return_details=True)
    assert out['phase_weights'] == pytest.approx([.5,.5])
    assert out['pathway_energy_eV_per_atom'] == pytest.approx(.25)
    assert calc_balanced_reaction_enthalpy([-7.,-8.,-6.5], [h,a,b], energy_basis='per_atom') == pytest.approx(.25)
    assert calc_reaction_enthalpy([1.,.2,.4], n_systems=3) == pytest.approx(.7)
    main = [['A',.6],['B',.4]]
    other = [[['A',.55],['B',.45]]]
    assert check_stoichiometry(main,other,delta=.11) == 1
    assert check_balanced_stoichiometry(main,other) == 0
    assert check_balanced_stoichiometry(get_structure_stoichiometry(h), [get_structure_stoichiometry(a),get_structure_stoichiometry(b)]) == 1
