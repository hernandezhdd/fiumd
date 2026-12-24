"""
Test charge and spin
"""
import torch
import torch.nn as nn

from _helpers import DTYPE, make_system, run_tests
from test_boundaries import _tiny_tensornet
from fiumd.ensembles import Ensemble
from fiumd.forces import ExternalNNPForce, TorchMDNetForce


def _items(n_sys=3):
    return [make_system(8 + 2 * k, k + 11, ["BondForce"], side=None) for k in range(n_sys)]


def _z(systems):
    return torch.cat([torch.arange(s.natoms) % 5 + 1 for s in systems])


def _batch(systems):
    return torch.cat([torch.full((s.natoms,), k, dtype=torch.long) for k, s in enumerate(systems)])


def _ensemble(items, model, charges=None, spins=None):
    """Ensemble whose NNP is a TorchMDNetForce built by hand with per-system q/s."""
    systems = [s for s, _ in items]
    force = TorchMDNetForce(model, _z(systems), _batch(systems), dtype=DTYPE,
                            charges=charges, spins=spins)
    ens = Ensemble(systems, dtype=DTYPE, nnp_model=force)
    ens.set_positions(torch.cat([x for _, x in items]))
    return ens


def _default_ensemble(items, model, **kw):
    """Ensemble that builds its own TorchMDNetForce from the model."""
    systems = [s for s, _ in items]
    ens = Ensemble(systems, dtype=DTYPE, nnp_model=model, nnp_embeddings=_z(systems), **kw)
    ens.set_positions(torch.cat([x for _, x in items]))
    return ens


def _expect_value_error(fn, must_contain, what):
    try:
        fn()
    except ValueError as e:
        assert must_contain in str(e), f"{what}: unexpected message {e}"
    else:
        raise AssertionError(f"{what}: expected ValueError")


class _NoChargeModel(nn.Module):
    """TorchMD-Net-like model whose forward has no q/s arguments."""

    def forward(self, z, pos, batch, box):
        nsys = int(batch.max().item()) + 1
        e = torch.zeros(nsys, 1, dtype=pos.dtype)
        e.index_add_(0, batch, (pos ** 2).sum(-1, keepdim=True))
        return e, None


class _ChargeSpinModel(nn.Module):
    """Mock model that uses both q and s and records what forward received."""

    def __init__(self):
        super().__init__()
        self.last_q = None
        self.last_s = None

    def forward(self, z, pos, batch, box, q=None, s=None):
        self.last_q = None if q is None else q.detach().clone()
        self.last_s = None if s is None else s.detach().clone()
        nsys = int(batch.max().item()) + 1
        q_atom = torch.zeros_like(batch, dtype=pos.dtype) if q is None else q[batch]
        s_atom = torch.zeros_like(batch, dtype=pos.dtype) if s is None else s[batch]
        scale = (1.0 + q_atom) * (1.0 + 2.0 * s_atom)
        e = torch.zeros(nsys, 1, dtype=pos.dtype)
        e.index_add_(0, batch, (scale * (pos ** 2).sum(-1)).unsqueeze(-1))
        return e, None


def test_nnp_charge_spin():
    model = _tiny_tensornet(cutoff=5.0)
    items = _items()
    tol = dict(rtol=1e-12, atol=1e-12)

    # 1. q = s = 0 is identical to not passing them
    ref = _default_ensemble(items, model)
    ens = _ensemble(items, model, charges=[0.0, 0.0, 0.0], spins=[0.0, 0.0, 0.0])
    assert torch.allclose(ens.energy, ref.energy, **tol), "zero q/s: energy"
    assert torch.allclose(ens.forces, ref.forces, **tol), "zero q/s: forces"

    # 2. changing q of one system changes only that system
    ens = _ensemble(items, model, charges=[0.0, 2.0, 0.0])
    changed = (ens.energy - ref.energy).abs() > 1e-10
    assert changed.tolist() == [False, True, False], f"q of system 1: energy changed {changed.tolist()}"
    sl, sl_ref = ens.split_by_system(ens.forces), ref.split_by_system(ref.forces)
    assert torch.allclose(sl[0], sl_ref[0], **tol), "q of system 1: forces of system 0 changed"
    assert torch.allclose(sl[2], sl_ref[2], **tol), "q of system 1: forces of system 2 changed"
    # q enters TensorNet as a (1 + 0.1 q) scaling: small but non-zero change
    assert (sl[1] - sl_ref[1]).abs().max() > 1e-10, "q of system 1: its forces did not change"

    # 3. a batch with mixed q gives what each system gives alone
    q, sp = [-1.0, 2.0, 1.0], [0.0, 1.0, 0.0]
    ens = _ensemble(items, model, charges=q)
    forces = ens.split_by_system(ens.forces)
    for k, item in enumerate(items):
        alone = _ensemble([item], model, charges=[q[k]])
        assert torch.allclose(ens.energy[k], alone.energy[0], **tol), f"batched vs alone: energy {k}"
        assert torch.allclose(forces[k], alone.forces, **tol), f"batched vs alone: forces {k}"

    # 4. Ensemble(nnp_charges=, nnp_spins=) equals building TorchMDNetForce by hand
    manual = _ensemble(items, model, charges=q, spins=sp)
    ens = _default_ensemble(items, model, nnp_charges=q, nnp_spins=sp)
    assert torch.allclose(ens.energy, manual.energy, **tol), "Ensemble passthrough: energy"
    assert torch.allclose(ens.forces, manual.forces, **tol), "Ensemble passthrough: forces"

    # 5. validation: one finite numeric value per system
    items2 = _items(2)
    for bad in ([1.0], [1.0, 2.0, 3.0], [[1.0, 2.0]], [float("nan"), 0.0], [float("inf"), 0.0]):
        for key in ("charges", "spins"):
            _expect_value_error(lambda: _ensemble(items2, model, **{key: bad}),
                                key, f"TorchMDNetForce {key}={bad}")
    _expect_value_error(lambda: _default_ensemble(items2, model, nnp_charges=[1.0, 2.0, 3.0]),
                        "charges", "Ensemble nnp_charges with wrong shape")
    for bad_bool in ([True, False], torch.tensor([True, False])):
        for key in ("charges", "spins"):
            try:
                _ensemble(items2, model, **{key: bad_bool})
            except TypeError as e:
                assert "bool" in str(e), f"TorchMDNetForce {key}={bad_bool}: unexpected message {e}"
            else:
                raise AssertionError(f"TorchMDNetForce {key}={bad_bool}: expected TypeError")

    # 6. q/s are rejected when nnp_model is None or a prebuilt Force
    s, _ = make_system(6, 7, [], side=None)
    nnp = ExternalNNPForce(lambda pos, batch, box: (pos ** 2).sum().reshape(1))
    for key in ("nnp_charges", "nnp_spins"):
        _expect_value_error(lambda: Ensemble([s], dtype=DTYPE, nnp_model=None, **{key: [1.0]}),
                            "nnp_charges/nnp_spins", f"{key} without nnp_model")
        _expect_value_error(lambda: Ensemble([s], dtype=DTYPE, nnp_model=nnp, **{key: [1.0]}),
                            "nnp_charges/nnp_spins", f"{key} with a prebuilt Force")

    # 7. a model whose forward has no q/s still works when none are given
    s, xyz = make_system(7, 5, [], side=None)
    force = TorchMDNetForce(_NoChargeModel(), _z([s]), torch.zeros(s.natoms, dtype=torch.long), dtype=DTYPE)
    assert force.charges is None and force.spins is None, "no q/s: buffers should be None"
    ens = Ensemble([s], dtype=DTYPE, nnp_model=force)
    ens.set_positions(xyz)
    assert torch.allclose(ens.forces, -2.0 * xyz, atol=1e-12), "no q/s: forces"


def test_nnp_spin_and_charge_forwarding():
    items = _items(3)
    systems = [s for s, _ in items]
    xyz = torch.cat([x for _, x in items])
    tol = dict(rtol=1e-12, atol=1e-12)

    # Spins alone: only s is forwarded and only systems with nonzero s change
    mock = _ChargeSpinModel()
    ref_mock = _ChargeSpinModel()
    ref = _default_ensemble(items, ref_mock)
    sp = [0.0, 1.5, 0.0]
    ens = _default_ensemble(items, mock, nnp_spins=sp)
    assert mock.last_q is None
    assert torch.allclose(mock.last_s, torch.tensor(sp, dtype=DTYPE), **tol)
    changed = (ens.energy - ref.energy).abs() > 1e-10
    assert changed.tolist() == [False, True, False], f"spin of system 1: changed {changed.tolist()}"
    sl, sl_ref = ens.split_by_system(ens.forces), ref.split_by_system(ref.forces)
    assert torch.allclose(sl[0], sl_ref[0], **tol)
    assert torch.allclose(sl[2], sl_ref[2], **tol)
    assert (sl[1] - sl_ref[1]).abs().max() > 1e-10

    # Both q and s forwarded accurately (matches manual TorchMDNetForce)
    q = [-1.0, 2.0, 0.5]
    sp2 = [0.5, 0.0, 1.0]
    mock_both = _ChargeSpinModel()
    ens_both = _default_ensemble(items, mock_both, nnp_charges=q, nnp_spins=sp2)
    assert torch.allclose(mock_both.last_q, torch.tensor(q, dtype=DTYPE), **tol)
    assert torch.allclose(mock_both.last_s, torch.tensor(sp2, dtype=DTYPE), **tol)

    manual_mock = _ChargeSpinModel()
    force = TorchMDNetForce(manual_mock, _z(systems), _batch(systems), dtype=DTYPE,
                            charges=q, spins=sp2)
    ens_manual = Ensemble(systems, dtype=DTYPE, nnp_model=force)
    ens_manual.set_positions(xyz)
    assert torch.allclose(ens_both.energy, ens_manual.energy, **tol)
    assert torch.allclose(ens_both.forces, ens_manual.forces, **tol)


if __name__ == "__main__":
    run_tests(globals())
