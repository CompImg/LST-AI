"""HD-BET checkpoint loading (regression test for PyTorch >= 2.16)."""
import pytest
import torch

from lst_ai.strip import _legacy_torch_load


@pytest.mark.needs_weights
def test_hdbet_checkpoint_loads_on_current_torch():
    # brainles_hd_bet's .model files predate PyTorch's zipfile format. From torch 2.16
    # the default weights_only=True loader rejects them, which broke skull stripping on
    # every fresh install. run_hdbet wraps the call in _legacy_torch_load; check that
    # loading one of the real checkpoints under it works, the same way run_hd_bet does.
    utils = pytest.importorskip("brainles_hd_bet.utils")
    utils.maybe_download_parameters(0)
    original = torch.load
    with _legacy_torch_load():
        state = torch.load(utils.get_params_fname(0), map_location=lambda s, loc: s)
    assert torch.load is original, "torch.load must be restored after the call"
    assert len(state) > 0
