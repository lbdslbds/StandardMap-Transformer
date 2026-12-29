"""Run the standard map benchmark or import the original single-script interfaces."""

from standard_map.cli import main
from standard_map.data import generate_standard_map_data, prepare_data
from standard_map.evaluation import predict_future_trajectory
from standard_map.models import TransformerModel
from standard_map.training import train_model

__all__ = [
    "TransformerModel",
    "generate_standard_map_data",
    "predict_future_trajectory",
    "prepare_data",
    "train_model",
]

if __name__ == "__main__":
    main()
