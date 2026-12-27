import h5py
import numpy as np

from data_adapters.uwa_channels import (
    inspect_channel,
    inspect_noise,
    load_channel_arrays,
    load_noise_beta,
)


def _channel_file(path):
    time_count, receivers, taps = 10, 2, 8
    compound = np.zeros((time_count, receivers, taps), dtype=[("real", "<f8"), ("imag", "<f8")])
    compound["real"][:, :, 1] = 1.0
    with h5py.File(path, "w") as handle:
        handle.create_dataset("h_hat", data=compound)
        params = handle.create_group("params")
        params.create_dataset("fs_delay", data=np.array([[1000.0]]))
        params.create_dataset("fs_time", data=np.array([[10.0]]))
        params.create_dataset("fc", data=np.array([[12000.0]]))
        handle.create_dataset("version", data=np.array([[1.0]]))
        handle.create_dataset("phi_hat", data=np.zeros((1000, receivers)))
        meta = handle.create_group("meta")
        meta.create_dataset("nsd", data=np.array([[2.0]]))


def _noise_file(path):
    receivers, lags = 2, 3
    beta_matlab = np.zeros((receivers, receivers, lags))
    beta_matlab[0, 0, 0] = 1
    beta_matlab[1, 1, 0] = 1
    with h5py.File(path, "w") as handle:
        handle.create_dataset("Fs", data=np.array([[48000.0]]))
        handle.create_dataset("R", data=np.array([[4000.0]]))
        handle.create_dataset("alpha", data=np.array([[2.0]]))
        handle.create_dataset("fc", data=np.array([[12000.0]]))
        handle.create_dataset("version", data=np.array([[1.0]]))
        # MATLAB v7.3 axes are reversed when h5py exposes them.
        handle.create_dataset("beta", data=np.transpose(beta_matlab, (2, 1, 0)))


def test_official_adapter_validates_axes_tracking_and_units(tmp_path):
    path = tmp_path / "channel.mat"
    _channel_file(path)
    info = inspect_channel(path)
    assert info["h_hat_shape_loaded"] == [10, 2, 8]
    assert info["axis_order_loaded"] == ["time", "receiver", "delay"]
    assert info["tracking_mode"] == "phi_hat"
    assert info["delay_drift_storage"] == "removed_from_h_hat_and_encoded_in_phi_hat"
    arrays = load_channel_arrays(path)
    assert arrays.h.shape == (10, 2, 8)
    assert np.iscomplexobj(arrays.h)
    assert arrays.metadata["nsd"] == 2.0


def test_noise_beta_is_returned_in_documented_matlab_order(tmp_path):
    path = tmp_path / "noise.mat"
    _noise_file(path)
    info = inspect_noise(path)
    assert info["bandwidth_hz"] == 4000.0
    assert info["alpha"] == 2.0
    beta, values = load_noise_beta(path)
    assert beta.shape == (2, 2, 3)
    assert values["R"] == 4000.0


def test_official_phase_precedence_is_valid_and_invalid_resampling_is_rejected(tmp_path):
    path = tmp_path / "channel.mat"
    _channel_file(path)
    with h5py.File(path, "r+") as handle:
        handle.create_dataset("theta_hat", data=np.zeros((1000, 2)))
        handle.create_dataset("f_resamp", data=np.ones((2, 1)))
    info = inspect_channel(path)
    assert info["valid"]
    assert info["tracking_mode"] == "phi_hat"
    assert any("precedence" in warning for warning in info["warnings"])
    with h5py.File(path, "r+") as handle:
        handle["f_resamp"][0, 0] = float("nan")
    info = inspect_channel(path)
    assert not info["valid"]
    assert any("f_resamp" in error for error in info["errors"])

