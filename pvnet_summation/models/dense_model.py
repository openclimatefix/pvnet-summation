"""Simple model which only uses outputs of PVNet for all locations"""

import torch
import torch.nn.functional as F
from torch import nn

from pvnet_summation.models.base_model import BaseModel
from pvnet_summation.types import SumTensorBatch


class DenseModel(BaseModel):
    """Neural network architecture based on naive dense layers

    This model flattens all the features into a 1D vector before feeding them into the sub network
    """

    def __init__(
        self,
        *,
        num_input_locations: int,
        input_quantiles: list[float],
        output_sequence_length: int,
        output_quantiles: list[float],
        output_network: torch.nn.Module,        
        predict_difference_from_sum: bool = False,
    ):
        """Neural network architecture based on naive dense layers

        Args:
            num_input_locations: The number of PVNet locations
            input_quantiles: The quantiles which PVNet predicts
            output_sequence_length: Number of time steps in the forecast
            output_quantiles: The quantiles to predict, in ascending order
            output_network: A partially instantiated network which maps the flattened PVNet
                outputs to the forecast. It is called with `in_features` and `out_features`.
            predict_difference_from_sum: Whether to predict the difference from the
                capacity-weighted sum of the PVNet median predictions, rather than the forecast
                directly
        """

        super().__init__(
            num_input_locations=num_input_locations,
            input_quantiles=input_quantiles,
            output_sequence_length=output_sequence_length,
            output_quantiles=output_quantiles,
        )

        self.predict_difference_from_sum = predict_difference_from_sum

        self.model = output_network(
            in_features=(
                self.num_input_locations * self.output_sequence_length * len(self.input_quantiles)
            ),
            out_features=self.num_output_features,
        )

        # Add linear layer if predicting difference from sum
        # This allows difference to be positive or negative
        if predict_difference_from_sum:
            self.model = nn.Sequential(
                self.model, 
                nn.Linear(self.num_output_features, self.num_output_features),
            )

    def forward(self, x: SumTensorBatch) -> torch.Tensor:
        """Run model forward"""

        x_in = torch.flatten(x["pvnet_outputs"], start_dim=1)
        out = self.model(x_in)

        # Shape: [batch_size, seq_length, num_quantiles]
        out = out.reshape(out.shape[0], self.output_sequence_length, len(self.output_quantiles))

        if self.predict_difference_from_sum:
            loc_sum = self.sum_of_locations(x).unsqueeze(-1)
            out = F.leaky_relu(loc_sum + out)

        return out
