import numpy as np
import pytest

from robots.arx.particle_fluids import load_particle_resets


@pytest.mark.parametrize("bad", ["nan", "shape", "integer", "empty"])
def test_invalid_particle_reset(tmp_path, bad):
    positions = np.zeros((3, 3), dtype=np.float32)
    if bad == "nan":
        positions[0, 0] = np.nan
    elif bad == "shape":
        positions = positions[:, :2]
    elif bad == "integer":
        positions = positions.astype(int)
    elif bad == "empty":
        positions = positions[:0]
    np.savez(tmp_path / "reset.npz", positions=positions, velocities=positions)
    entry = dict(system_prim="/World/System", particles_prim="/World/Water", reset_file="reset.npz")
    with pytest.raises(ValueError, match="finite floating Nx3"):
        load_particle_resets(tmp_path, [entry])


def test_particle_reset_keeps_local_coordinates_and_order(tmp_path):
    positions = np.arange(12, dtype=np.float32).reshape(4, 3)
    velocities = -positions
    np.savez(tmp_path / "reset.npz", positions=positions, velocities=velocities)
    entry = dict(system_prim="/World/System", particles_prim="/World/Water", reset_file="reset.npz")
    result = load_particle_resets(tmp_path, [entry])
    np.testing.assert_array_equal(result[0][1], positions)
    np.testing.assert_array_equal(result[0][2], velocities)
