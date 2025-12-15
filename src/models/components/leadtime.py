# From: https://github.com/openclimatefix/metnet/tree/main
import torch
import torch.nn as nn
import einops


class LeadTimeConditioner(nn.Module):
    """
    Lead time conditioner class.
    The lead time conditioner for MetNet-2, based on 'FiLM: Visual
    Reasoning with a General Conditioning Layer.
    Paper: https://arxiv.org/pdf/1709.07871.pdf

    """
    def forward(self, x: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        """
        Add the conditioning to the input tensor.
        Args:
            x: Input tensor
            scale: Scale parameter
            bias: Bias parameter

        Returns:
            Input tensor with the scale multiplied to it and bias added
        """
        scale = scale.unsqueeze(2).unsqueeze(3).expand_as(x)
        bias  = bias.unsqueeze(2).unsqueeze(3).expand_as(x)
        return (scale * x) + bias
    

class TimeEmbedder(nn.Module):
    """
    (ConditionWithTimeMetNet2)
    Compute Scale and bias for conditioning on time.
    """
    def __init__(self, forecast_steps:int, hidden_dim:int, num_feature_maps:int):
        """
        Compute the scale and bias factors for conditioning convolutional blocks on forecast time.

        Args:
            forecast_steps: Number of forecast steps
            hidden_dim: Hidden dimension size
            num_feature_maps: (Channel out) Max number of channels in the blocks, to generate enough
            scale+bias values
                This means extra values will be generated, but keeps implementation simpler
        """
        super().__init__()
        self.forecast_steps = forecast_steps
        self.num_feature_maps = num_feature_maps
        self.lead_time_network = nn.ModuleList(
            [
                nn.Linear(in_features=forecast_steps, out_features=hidden_dim),
                nn.Linear(in_features=hidden_dim, out_features=2 * num_feature_maps),
            ]
        )

    def forward(self, x: torch.Tensor, timestep: int):
        """
        Get the scale and bias for the conditioning layers.
        From the FiLM paper, each feature map (i.e. channel) has its own scale and bias layer,
        so needs a scale and bias for each feature map to be generated
        Args:
            x: The Tensor that is used
            timestep: Index of the timestep to use, between 0 and forecast_steps
        Returns:
            2 Tensors of shape (Batch, num_feature_maps)
        """
        # One hot encode the timestep
        # timesteps = torch.zeros(x.size()[0], self.forecast_steps, dtype=torch.long).type_as(x)
        # timesteps[:, timestep] = 1
        timesteps = torch.nn.functional.one_hot(timestep, num_classes=self.forecast_steps).type_as(x)
        # Get scales and biases
        for layer in self.lead_time_network:
            timesteps = layer(timesteps)
        scales_and_biases = timesteps
        scales_and_biases = einops.rearrange(
            scales_and_biases,
            "b (block sb) -> b block sb",
            block=self.num_feature_maps,
            sb=2,
        )
        return scales_and_biases[:, :, 0], scales_and_biases[:, :, 1]
