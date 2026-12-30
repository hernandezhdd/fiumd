"""Periodic boundaries: non-periodic (vacuum) systems and cutoff vs box checks."""
import warnings

import torch

from _helpers import (ALL_FORCES, DTYPE, build_ensemble, chain, make_system, run_tests,
                      system_from_molecule)
from fiumd.ensembles import Ensemble
from fiumd.wrapper import WrapperEnsemble


def _expect_value_error(fn, *fragments):
    try:
        fn()
    except ValueError as e:
        for f in fragments:
            assert f in str(e), f"{f!r} not in error message: {e}"
        return
    raise AssertionError("expected ValueError")


def _vacuum_system(n, seed, terms=ALL_FORCES, cutoff=None):
    mol, xyz = chain(n, seed)
    return system_from_molecule(mol, terms, side=None, cutoff=cutoff), xyz


def _caught_warnings(fn):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fn()
    return [str(x.message) for x in w]


# --- non-periodic systems ---------------------------------------------------------

def test_box_none_is_nonperiodic_and_finite():
    s, xyz = _vacuum_system(12, 1)
    assert not s.periodic
    ens = build_ensemble([(s, xyz)])
    assert torch.isfinite(ens.energy).all() and torch.isfinite(ens.forces).all()


def test_vacuum_equals_huge_periodic_box():
    for terms in (["BondForce"], ["RepulsionCGForce"], ["DihedralForce"], ALL_FORCES):
        s_vac, xyz = _vacuum_system(15, 2, terms)
        s_box, _ = make_system(15, 2, terms, side=1.0e4)
        e_vac, e_box = build_ensemble([(s_vac, xyz)]), build_ensemble([(s_box, xyz)])
        assert torch.equal(e_vac.energy, e_box.energy), terms
        assert torch.equal(e_vac.forces, e_box.forces), terms


def test_vacuum_does_not_wrap_long_molecules():
    """A 40-bead chain (~60 Å long) in vacuum: nothing is wrapped, unlike in a small box."""
    s_vac, xyz = _vacuum_system(40, 3, ["RepulsionCGForce"])
    s_box, _ = make_system(40, 3, ["RepulsionCGForce"], side=20.0, cutoff=10.0)
    e_vac = build_ensemble([(s_vac, xyz)])
    ens = build_ensemble([(s_box, xyz)])
    far = (e_vac.pairs_distances > 20.0).sum()
    assert far > 0 and (ens.pairs_distances <= 20.0 * 3 ** 0.5 / 2 + 1e-9).all()


def test_mixed_periodic_and_vacuum_ensemble():
    items = [_vacuum_system(12, 4), make_system(10, 5, ALL_FORCES, side=20.0, cutoff=9.0),
             _vacuum_system(9, 6, ["BondForce", "RepulsionCGForce"])]
    ens = build_ensemble(items)
    forces = ens.split_by_system(ens.forces)
    for k, item in enumerate(items):
        alone = build_ensemble([item])
        assert abs(float(ens.energy[k] - alone.energy[0])) < 1e-9, k
        assert float((forces[k] - alone.forces).abs().max()) < 1e-9, k


def test_invalid_boxes_raise():
    mol, _ = chain(5, 0)
    _expect_value_error(lambda: system_from_molecule(mol, ["BondForce"], side=0.0), "box=None")
    _expect_value_error(lambda: system_from_molecule(mol, ["BondForce"], side=-10.0), "box=None")


def test_wrapper_leaves_vacuum_systems_alone():
    s_vac, xyz_vac = _vacuum_system(8, 7)
    s_box, xyz_box = make_system(8, 8, ALL_FORCES, side=10.0, cutoff=5.0)
    xyz_box = xyz_box + 35.0                       # outside the box: should be wrapped
    ens = build_ensemble([(s_vac, xyz_vac), (s_box, xyz_box)])
    WrapperEnsemble(ens)()
    pos_vac, pos_box = ens.split_by_system(ens.positions)
    assert torch.equal(pos_vac, xyz_vac)
    assert torch.isfinite(pos_box).all() and not torch.equal(pos_box, xyz_box)


def test_wrapper_without_molecule():
    from fiumd.parameters import Parameters
    from fiumd.systems import System
    from _helpers import FakeFF

    mol, xyz = chain(8, 9)
    # System with molecule=None and bond parameters: falls back to params.bond_params["idx"]
    params_bonded = Parameters(FakeFF(), mol, ["Bonds", "RepulsionCG"], precision=DTYPE)
    s_bonded = System(molecule=None, force_terms=["BondForce"], params=params_bonded,
                      box=torch.full((3,), 20.0, dtype=DTYPE))
    # System with molecule=None and no bonds at all: every bead wrapped individually
    params_unbonded = Parameters(FakeFF(), mol, ["RepulsionCG"], precision=DTYPE)
    s_unbonded = System(molecule=None, force_terms=["RepulsionCGForce"], params=params_unbonded,
                        box=torch.full((3,), 20.0, dtype=DTYPE), cutoff=8.0)

    ens = build_ensemble([(s_bonded, xyz + 35.0), (s_unbonded, xyz + 35.0)])
    wrapper = WrapperEnsemble(ens)
    assert len(wrapper.groups_per_system[0]) == 1 and len(wrapper.nongrouped_per_system[0]) == 0
    assert len(wrapper.groups_per_system[1]) == 0 and len(wrapper.nongrouped_per_system[1]) == 8
    wrapper()
    p0, p1 = ens.split_by_system(ens.positions)
    assert torch.isfinite(p0).all() and torch.isfinite(p1).all()
    assert (p1 >= 0).all() and (p1 < 20.0).all()


# --- cutoff vs box ----------------------------------------------------------------------

def test_repulsion_cutoff_larger_than_half_box_raises():
    s, xyz = make_system(10, 1, ALL_FORCES, side=15.0, cutoff=8.0)
    _expect_value_error(lambda: build_ensemble([(s, xyz)]), "System 0", "7.5")
    s_ok, xyz = make_system(10, 1, ALL_FORCES, side=15.0, cutoff=7.5)   # exactly half: allowed
    build_ensemble([(s_ok, xyz)])


def test_warning_only_for_periodic_repulsion_without_cutoff():
    periodic_no_cutoff = make_system(10, 1, ALL_FORCES, side=30.0)
    periodic_cutoff = make_system(10, 2, ALL_FORCES, side=30.0, cutoff=10.0)
    vacuum = _vacuum_system(10, 3)
    no_repulsion = make_system(10, 4, ["BondForce", "DihedralForce"], side=30.0)

    msgs = _caught_warnings(lambda: build_ensemble([periodic_cutoff, periodic_no_cutoff, vacuum]))
    assert len(msgs) == 1 and "[1]" in msgs[0], msgs
    assert _caught_warnings(lambda: build_ensemble([periodic_cutoff, vacuum, no_repulsion])) == []


def test_set_box_checks():
    items = [_vacuum_system(8, 1), make_system(8, 2, ALL_FORCES, side=20.0, cutoff=9.0)]
    ens = build_ensemble(items)
    orig_box = ens.box.clone()
    orig_box_exp = ens._box_expanded.clone()
    orig_energy = ens.energy.clone()
    orig_forces = ens.forces.clone()

    _expect_value_error(lambda: ens.set_box(torch.tensor([[10.0] * 3, [20.0] * 3], dtype=DTYPE)),
                        "non-periodic")
    _expect_value_error(lambda: ens.set_box(torch.tensor([[0.0] * 3, [float("inf")] * 3], dtype=DTYPE)),
                        "finite")
    _expect_value_error(lambda: ens.set_box(torch.tensor([[0.0] * 3, [float("nan")] * 3], dtype=DTYPE)),
                        "finite")
    _expect_value_error(lambda: ens.set_box(torch.tensor([[0.0] * 3, [16.0] * 3], dtype=DTYPE)),
                        "RepulsionCGForce cutoff")
    # Failed set_box calls must leave ensemble state untouched
    assert torch.equal(ens.box, orig_box)
    assert torch.equal(ens._box_expanded, orig_box_exp)
    assert torch.equal(ens.energy, orig_energy)
    assert torch.equal(ens.forces, orig_forces)

    ens.set_box(torch.tensor([[0.0] * 3, [25.0] * 3], dtype=DTYPE))
    assert torch.equal(ens._box_expanded, ens.box[ens.pair_to_system])


def test_set_box_recomputes_geometry_and_forces():
    s_small, xyz = make_system(15, 2, ALL_FORCES, side=25.0, cutoff=8.0)
    s_tight, _ = make_system(15, 2, ALL_FORCES, side=16.0, cutoff=8.0)
    ens = build_ensemble([(s_small, xyz)])
    ref = build_ensemble([(s_tight, xyz)])
    assert not torch.allclose(ens.energy, ref.energy)  # periodic images differ between 25 Å and 16 Å

    ens.set_box(torch.tensor([[16.0] * 3], dtype=DTYPE))
    assert torch.allclose(ens.pairs_distances, ref.pairs_distances, atol=1e-12)
    assert torch.allclose(ens.energy, ref.energy, atol=1e-12)
    assert torch.allclose(ens.forces, ref.forces, atol=1e-12)


def test_set_box_before_set_positions():
    s, xyz = make_system(10, 3, ALL_FORCES, side=25.0, cutoff=8.0)
    ens = Ensemble([s], dtype=DTYPE)
    ens.set_box(torch.tensor([[18.0] * 3], dtype=DTYPE))
    ens.set_positions(xyz)
    ref = build_ensemble([make_system(10, 3, ALL_FORCES, side=18.0, cutoff=8.0)])
    assert torch.allclose(ens.energy, ref.energy, atol=1e-12)
    assert torch.allclose(ens.forces, ref.forces, atol=1e-12)


# --- NNP box handling ------------------------------------------------------------------

def _tiny_tensornet(cutoff=5.0):
    from torchmdnet.models.model import create_model
    torch.manual_seed(0)
    args = dict(model="tensornet", embedding_dimension=16, num_layers=1, num_rbf=8, rbf_type="expnorm",
                trainable_rbf=False, activation="silu", cutoff_lower=0.0, cutoff_upper=cutoff, max_z=30,
                max_num_neighbors=64, equivariance_invariance_group="O(3)", derivative=False,
                reduce_op="add", output_model="Scalar", prior_model=None, atom_filter=-1, precision=64,
                static_shapes=False, check_errors=True, box_vecs=None, charge=False, spin=False,
                vector_cutoff=False, aggr="add", num_heads=1, attn_activation="silu",
                distance_influence="both", neighbor_embedding=True, standardize=False, mean=0.0, std=1.0)
    return create_model(args)


def _nnp_ensemble(items, model):
    systems = [s for s, _ in items]
    z = torch.cat([torch.arange(s.natoms) % 5 + 1 for s in systems])
    ens = Ensemble(systems, dtype=DTYPE, nnp_model=model, nnp_embeddings=z)
    ens.set_positions(torch.cat([x for _, x in items]))
    return ens


def test_nnp_cutoff_larger_than_half_box_raises():
    model = _tiny_tensornet(cutoff=5.0)
    items = [make_system(8, 1, ["BondForce"], side=9.0)]
    _expect_value_error(lambda: _nnp_ensemble(items, model), "NNP cutoff 5")


def test_nnp_vacuum_and_periodic_in_one_ensemble():
    model = _tiny_tensornet(cutoff=5.0)
    vac = _vacuum_system(10, 1, ["BondForce"])
    box = make_system(9, 2, ["BondForce"], side=12.0)
    mixed = _nnp_ensemble([vac, box], model)
    assert mixed.force_modules[-1].box is not None
    for k, item in enumerate([vac, box]):
        alone = _nnp_ensemble([item], model)       # vacuum alone: NNP gets box=None
        assert abs(float(mixed.energy[k] - alone.energy[0])) < 1e-9, k
        assert float((mixed.split_by_system(mixed.forces)[k] - alone.forces).abs().max()) < 1e-9, k
    assert _nnp_ensemble([vac], model).force_modules[-1].box is None


def test_nnp_vacuum_and_periodic_float32():
    """NNP_NONPERIODIC_BOX (1e6 Å) must stay exact in float32, including shifted coordinates."""
    model = _tiny_tensornet(cutoff=5.0)
    s_vac, xyz_vac = _vacuum_system(10, 1, ["BondForce"])
    s_box, xyz_box = make_system(9, 2, ["BondForce"], side=12.0)
    xyz_vac = (xyz_vac - 500.0).to(torch.float32)
    xyz_box = xyz_box.to(torch.float32)

    z_mixed = torch.cat([torch.arange(s.natoms) % 5 + 1 for s in (s_vac, s_box)])
    mixed = Ensemble([s_vac, s_box], dtype=torch.float32, nnp_model=model, nnp_embeddings=z_mixed)
    mixed.set_positions(torch.cat([xyz_vac, xyz_box]))

    z_vac = torch.arange(s_vac.natoms) % 5 + 1
    alone = Ensemble([s_vac], dtype=torch.float32, nnp_model=model, nnp_embeddings=z_vac)
    alone.set_positions(xyz_vac)

    assert torch.allclose(mixed.energy[0], alone.energy[0], atol=1e-6)
    assert torch.allclose(mixed.split_by_system(mixed.forces)[0], alone.forces, atol=1e-6)


def test_nnp_set_box_updates_energy_and_forces():
    model = _tiny_tensornet(cutoff=5.0)
    s_big, xyz = make_system(12, 2, ["BondForce"], side=25.0)
    s_small, _ = make_system(12, 2, ["BondForce"], side=11.0)
    ens = _nnp_ensemble([(s_big, xyz)], model)
    ref = _nnp_ensemble([(s_small, xyz)], model)
    assert not torch.allclose(ens.energy, ref.energy)

    ens.set_box(torch.tensor([[11.0] * 3], dtype=DTYPE))
    assert torch.allclose(ens.energy, ref.energy, atol=1e-9)
    assert torch.allclose(ens.forces, ref.forces, atol=1e-9)


if __name__ == "__main__":
    run_tests(globals())
