import torch
import torch.nn.functional as F


def test_model_forward(model, batch):
    y_quantiles = model(batch)

    # batch size=2, output_sequence_length=16, num_quantiles=3
    assert tuple(y_quantiles.shape) == (2, 16, 3), y_quantiles.shape


def test_model_backward(model, batch):
    y_hat = model(batch)
    # Calculate a loss and backward to check gradients flow through the model
    loss = F.l1_loss(y_hat, torch.zeros_like(y_hat))
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())
