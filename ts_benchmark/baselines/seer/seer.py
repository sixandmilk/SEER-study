import json
import time
from pathlib import Path

import torch

from ts_benchmark.baselines.deep_forecasting_model_base import DeepForecastingModelBase
from ts_benchmark.baselines.seer.models.seer_model import SEERModel

# model hyper params
MODEL_HYPER_PARAMS = {
    "e_layers": 1,
    "d_model": 512,
    "d_score": 512,
    "d_ff": 2048,
    "hidden_size": 256,
    "freq": "h",
    "n_heads": 8,
    "factor": 3,
    "patch_len": 16,
    "stride": 8,
    "output_attention": 0,
    "dropout": 0.1,
    "activation": "gelu",
    "head_dropout": 0.1,
    "batch_size": 32,
    "lradj": "type3",
    "lr": 0.0001,
    "num_epochs": 100,
    "num_workers": 0,
    "patience": 5,
    "num_experts": 4,
    "noisy_gating": True,
    "k": 1,
    "CI": True,
    "parallel_strategy": "DP",
    "loss": "MAE",
    "scaling": 0.5,
    "score_threshold": 0.2,
    # The graph branch is opt-in so existing non-WF151 experiments keep the
    # original SEER computation unless a compatible spectral cache is supplied.
    "graph_spectral_enabled": False,
    "graph_spectral_energy_router": False,
    "graph_spectral_band_mode": "fixed_index",
    "graph_spectral_band_sharpness": 20.0,
    "graph_hidden_dim": 32,
    "graph_spectral_knn_k": 10,
    "graph_spectral_cache_dir": None,
    "graph_spectral_data_path": None,
    "graph_spectral_target_channel": None,
}


class SEER(DeepForecastingModelBase):
    """
    seer adapter class.

    This class adapts the SEERModel to the DeepForecastingModelBase framework.
    It handles model initialization and the processing logic.
    """

    def __init__(self, **kwargs):
        """
        Initializes the seer adapter.

        It passes the model-specific hyperparameters and any user-provided overrides
        to the base class constructor.
        """
        super(SEER, self).__init__(MODEL_HYPER_PARAMS, **kwargs)

    @property
    def model_name(self):
        """
        Returns the name of the model.
        """
        return "seer"

    def _init_model(self):
        """
        Initializes the underlying SEERModel instance using the unified configuration.
        """
        model = SEERModel(self.config)
        if getattr(self.config, "spectral_band_checkpoint", None):
            branch = model.augmented_embedding.graph_spectral_branch
            if branch.band_mode != "fixed_index":
                print(json.dumps({
                    "initial_band_boundaries": branch.band_boundaries().detach().tolist(),
                    "band_sharpness": branch.band_sharpness,
                }), flush=True)
        return model

    def multi_forecasting_hyper_param_tune(self, train_data):
        super().multi_forecasting_hyper_param_tune(train_data)
        self.config.model_channel_order = [str(name) for name in train_data.columns]

    def single_forecasting_hyper_param_tune(self, train_data):
        super().single_forecasting_hyper_param_tune(train_data)
        self.config.model_channel_order = [str(name) for name in train_data.columns]

    def forecast_fit(self, *args, **kwargs):
        if not getattr(self.config, "energy_router_checkpoint", None):
            return super().forecast_fit(*args, **kwargs)
        started = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        result = super().forecast_fit(*args, **kwargs)
        print(json.dumps({
            "training_seconds": time.perf_counter() - started,
            "peak_cuda_allocated_bytes": (
                torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
            ),
        }), flush=True)
        return result

    def validate(self, valid_data_loader, series_dim, criterion):
        if not getattr(self.config, "energy_router_checkpoint", None):
            return super().validate(valid_data_loader, series_dim, criterion)
        model = self.model.module if isinstance(self.model, torch.nn.DataParallel) else self.model
        embedding = model.augmented_embedding
        branch, fusion = embedding.graph_spectral_branch, embedding.gated_residual_fusion
        self._energy_validation_mse = None
        batch_count = 0

        def batches():
            nonlocal batch_count
            for index, batch in enumerate(valid_data_loader):
                batch_count += 1
                branch.collect_diagnostics = fusion.collect_diagnostics = index == 0
                yield batch

        self._energy_validation_series_dim = series_dim
        try:
            loss = super().validate(batches(), series_dim, criterion)
        finally:
            branch.collect_diagnostics = fusion.collect_diagnostics = False
            self._energy_validation_series_dim = None
        self._energy_validation = {
            **{name: value.tolist() for name, value in branch.diagnostics.items()},
            "gate_mean": fusion.gate_mean.item(),
            "validation_mae": float(loss),
            "validation_mse": self._energy_validation_mse.item() / batch_count,
        }
        return loss

    def save_checkpoint(self, model):
        state = super().save_checkpoint(model)
        path = getattr(self.config, "energy_router_checkpoint", None)
        if path:
            path = Path(path)
            temporary = path.with_suffix(".tmp")
            torch.save(state, temporary)
            temporary.replace(path)
            print(json.dumps({"checkpoint": str(path), **self._energy_validation}), flush=True)
        band_path = getattr(self.config, "spectral_band_checkpoint", None)
        if band_path:
            path = Path(band_path)
            temporary = path.with_suffix(".tmp")
            torch.save(state, temporary)
            temporary.replace(path)
            module = model.module if isinstance(model, torch.nn.DataParallel) else model
            branch = module.augmented_embedding.graph_spectral_branch
            with torch.no_grad():
                if branch.band_mode != "fixed_index":
                    print(json.dumps({
                        "band_boundaries": branch.band_boundaries().tolist(),
                        "band_mask_mass": branch.frequency_masks().mean(dim=1).tolist(),
                    }), flush=True)
        return state

    def _process(self, input, target, input_mark, target_mark):
        """
        Executes the model's forward pass and formats the output for the training loop.

        Args:
            input (torch.Tensor): The input data for the model.
            target (torch.Tensor): The target data (not used by this model's forward pass).
            input_mark (torch.Tensor): The time features for the input.
            target_mark (torch.Tensor): The time features for the target.

        Returns:
            dict: A dictionary containing the model's raw output and any additional loss.
                  - 'output': The forecasting result from the model.
                  - 'additional_loss': The importance loss from the model, to be added to the main loss.
        """
        # SEERModel's forward pass requires 'input' and 'input_mark'.
        output, loss_importance = self.model(input, input_mark)
        series_dim = getattr(self, "_energy_validation_series_dim", None)
        if series_dim is not None:
            horizon = self.config.horizon
            error = output[:, -horizon:, :series_dim] - target[:, -horizon:, :series_dim]
            mse = error.square().mean()
            if self._energy_validation_mse is None:
                self._energy_validation_mse = mse
            else:
                self._energy_validation_mse += mse

        # The training loop in the base class expects a dictionary.
        # It will use 'output' to calculate the primary loss (e.g., MSE, MAE)
        # and add 'additional_loss' to it.
        # We call .mean() on the additional loss to ensure it's a scalar,
        # consistent with the original implementation's logic.
        out_loss = {"output": output}
        if self.model.training:
            out_loss["additional_loss"] = loss_importance
        return out_loss
