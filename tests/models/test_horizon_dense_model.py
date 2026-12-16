import pytest
import torch
import torch.nn.functional as F

from pvnet_summation.models.horizon_dense_model import HorizonDenseModel


@pytest.fixture(params=[False, True], ids=["crossing", "non_crossing"])
def horizon_dense_model(request, model_kwargs):
    return HorizonDenseModel(
        force_non_crossing=request.param,
        use_horizon_encoding=True,
        **model_kwargs,
    )


def test_model_forward(horizon_dense_model, batch):
    y_quantiles = horizon_dense_model(batch)

    # batch size=2, output_sequence_length=16, num_quantiles=3
    assert tuple(y_quantiles.shape) == (2, 16, 3), y_quantiles.shape


def test_model_backward(horizon_dense_model, batch):
    y_hat = horizon_dense_model(batch)
    # Calculate a loss and backward to check gradients flow through the model
    loss = F.l1_loss(y_hat, torch.zeros_like(y_hat))
    loss.backward()
    assert all(p.grad is not None for p in horizon_dense_model.parameters())
