"""match_pair_indices must find every pair or raise; it must never return a wrong index."""
import torch

from _helpers import chain, run_tests, system_from_molecule
from fiumd.ensembles import Ensemble, match_pair_indices

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _all_pairs(n, device):
    i, j = torch.triu_indices(n, n, offset=1, device=device)
    return torch.stack([i, j], dim=1)


def _expect_value_error(fn, *fragments):
    try:
        fn()
    except ValueError as e:
        for f in fragments:
            assert f in str(e), f"{f!r} not in error message: {e}"
        return
    raise AssertionError("expected ValueError")


def test_finds_pairs_in_either_order():
    for dev in DEVICES:
        unique = _all_pairs(6, dev)
        target = torch.tensor([[3, 1], [0, 5], [4, 2], [1, 3]], device=dev)
        idx = match_pair_indices(unique, target, 6)
        assert torch.equal(unique[idx], torch.sort(target, dim=1).values)


def test_missing_pair_raises_instead_of_wrong_index():
    # (0, 2) is not in the list: searchsorted points at (0, 3), which used to be returned
    for dev in DEVICES:
        unique = torch.tensor([[0, 1], [0, 3], [1, 2]], device=dev)
        _expect_value_error(lambda: match_pair_indices(unique, torch.tensor([[2, 0]], device=dev), 4),
                            "1 of 1 pairs", "(0, 2)")


def test_missing_pair_beyond_last_raises():
    # hash larger than every hash in the list: used to index past the end
    for dev in DEVICES:
        unique = _all_pairs(4, dev)
        _expect_value_error(lambda: match_pair_indices(unique, torch.tensor([[1, 2], [4, 5]], device=dev), 6),
                            "1 of 2 pairs", "(4, 5)")


def test_out_of_range_index_raises():
    unique = _all_pairs(4, "cpu")
    _expect_value_error(lambda: match_pair_indices(unique, torch.tensor([[1, 4]]), 4), "outside [0, 4)")
    _expect_value_error(lambda: match_pair_indices(unique, torch.tensor([[-1, 2]]), 4), "outside [0, 4)")


def test_empty_inputs():
    unique = _all_pairs(4, "cpu")
    assert match_pair_indices(unique, torch.empty((0, 2), dtype=torch.long), 4).shape == (0,)
    _expect_value_error(lambda: match_pair_indices(torch.empty((0, 2), dtype=torch.long),
                                                   torch.tensor([[0, 1]]), 4), "not in the pair list")


def _repulsion_system_with_bonds(bonds):
    mol, xyz = chain(5, 0)
    mol.bonds = torch.tensor(bonds).numpy().astype("uint32")
    # Parameters without 'Bonds', so only the exclusions read the bad topology
    return system_from_molecule(mol, ["RepulsionCGForce"], ["RepulsionCG"]), xyz


def test_ensemble_reports_bond_to_atom_outside_system():
    ok, _ = _repulsion_system_with_bonds([[0, 1], [1, 2]])
    bad, _ = _repulsion_system_with_bonds([[0, 1], [1, 7]])
    _expect_value_error(lambda: Ensemble([ok, bad], dtype=torch.float64),
                        "System 1", "exclusion pairs", "(1, 7)")


def test_ensemble_reports_atom_bonded_to_itself():
    bad, _ = _repulsion_system_with_bonds([[0, 1], [2, 2]])
    _expect_value_error(lambda: Ensemble([bad], dtype=torch.float64), "System 0", "(2, 2)")


if __name__ == "__main__":
    run_tests(globals())
