"""Tests for Ensemble.nonfinite_systems(), Ensemble.check_finite(), and NonFiniteStateError."""
import torch

from _helpers import ALL_FORCES, build_ensemble, make_system, run_tests
from fiumd.ensembles import NonFiniteStateError
from fiumd.integrator import VelocityVerletIntegrator


def _three_system_ensemble(device="cpu"):
    items = [
        make_system(6, 31, ALL_FORCES, side=30.0, cutoff=10.0),
        make_system(5, 32, ["BondForce", "RepulsionCGForce"], side=None),
        make_system(4, 33, ["BondForce"], side=None),
    ]
    ens = build_ensemble(items, device=device)
    ens.set_velocities(torch.full_like(ens.positions, 0.01))
    return ens


def test_healthy_ensemble_fast_path():
    """Healthy ensembles return [] from nonfinite_systems() and pass check_finite() on CPU and CUDA."""
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        ens = _three_system_ensemble(device=dev)
        assert ens.nonfinite_systems() == []
        ens.check_finite()


def test_detects_nan_and_inf_in_each_field():
    """NaN, +inf, and -inf in positions, velocities, forces, or energy identify exact system and field."""
    bad_values = (float("nan"), float("inf"), float("-inf"))
    cases = (
        (0, "positions"),
        (1, "velocities"),
        (2, "forces"),
        (1, "energy"),
    )
    for sys_idx, field in cases:
        for bad_val in bad_values:
            ens = _three_system_ensemble()
            if field == "energy":
                ens.energy[sys_idx] = bad_val
            else:
                atom_idx = int(ens.atom_offsets[sys_idx].item()) + 1
                getattr(ens, field)[atom_idx, 2] = bad_val

            assert ens.nonfinite_systems() == [sys_idx], (sys_idx, field, bad_val)
            try:
                ens.check_finite()
            except NonFiniteStateError as exc:
                assert isinstance(exc, RuntimeError)
                assert exc.system_indices == [sys_idx]
                assert exc.fields == {sys_idx: [field]}
                assert f"system {sys_idx}" in str(exc) and field in str(exc)
            else:
                raise AssertionError(f"expected NonFiniteStateError for {sys_idx}, {field}, {bad_val}")


def test_multiple_systems_and_multiple_fields_sorted():
    """Simultaneous corruption across multiple systems and fields returns sorted indices and exact fields."""
    ens = _three_system_ensemble()
    off0 = int(ens.atom_offsets[0].item())
    off2 = int(ens.atom_offsets[2].item())

    # Corrupt system 2 (positions, energy) and system 0 (velocities, forces); keep system 1 healthy
    ens.positions[off2 + 2, 0] = float("nan")
    ens.energy[2] = float("inf")
    ens.forces[off0 + 3, 1] = float("-inf")
    ens.velocities[off0 + 0, 2] = float("nan")

    assert ens.nonfinite_systems() == [0, 2]
    try:
        ens.check_finite()
    except NonFiniteStateError as exc:
        assert exc.system_indices == [0, 2]
        assert exc.fields == {
            0: ["velocities", "forces"],
            2: ["positions", "energy"],
        }
        msg = str(exc)
        assert "system 0 (velocities, forces)" in msg
        assert "system 2 (positions, energy)" in msg
    else:
        raise AssertionError("expected NonFiniteStateError")


def test_graceful_shutdown_in_md_loop():
    """MD loop catches NonFiniteStateError cleanly and still reads healthy systems' state."""
    ens = _three_system_ensemble()
    vv = VelocityVerletIntegrator(dt=0.5, ensemble=ens)

    caught = None
    completed_steps = 0
    try:
        for step in range(10):
            vv()
            if step == 3:
                # Simulate a localized blow-up in system 1 only
                off1 = int(ens.atom_offsets[1].item())
                ens.velocities[off1, 0] = float("nan")
            ens.check_finite()
            completed_steps += 1
    except NonFiniteStateError as exc:
        caught = exc

    assert caught is not None
    assert completed_steps == 3
    assert caught.system_indices == [1]
    assert caught.fields == {1: ["velocities"]}
    # Healthy systems (0 and 2) remain readable for checkpointing before exit
    pos_by_sys = ens.split_by_system(ens.positions)
    assert torch.isfinite(pos_by_sys[0]).all()
    assert torch.isfinite(pos_by_sys[2]).all()


if __name__ == "__main__":
    run_tests(globals())
