import csv
from pathlib import Path

import torch

from ts_benchmark.baselines.deep_forecasting_model_base import DeepForecastingModelBase
from ts_benchmark.baselines.seer.models.seer_model import SEERModel
from ts_benchmark.baselines.seer.routing_stats import RoutingStats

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
    "routing_mode": "topk",
    "top_p": 0.9,
    "moe_balance_type": "original",
    "xcpd_balance_weight": 1.0,
    "xcpd_balance_eps": 1e-8,
    "routing_stats_path": None,
    "checkpoint_path": None,
    "CI": True,
    "parallel_strategy": "DP",
    "loss": "MAE",
    "scaling": 0.5,
    "score_threshold": 0.2,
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
        cluster = model.augmented_embedding.cluster
        self._stats_started = False
        setting = f"k={cluster.k}" if cluster.routing_mode == "topk" else f"p={cluster.top_p}"
        print(
            f"SEER routing mode={cluster.routing_mode} {setting} "
            f"routing_experts={cluster.num_experts} shared_experts=1 "
            f"horizon={self.config.pred_len} moe_balance_type={cluster.moe_balance_type} "
            f"xcpd_balance_weight={cluster.xcpd_balance_weight} "
            f"xcpd_balance_eps={cluster.xcpd_balance_eps} noisy_gating={cluster.noisy_gating}"
        )
        return model

    def _routing_cluster(self):
        model = self.model
        if isinstance(model, torch.nn.DataParallel):
            model = model.module
        return model.augmented_embedding.cluster

    def _start_epoch_phase(self):
        cluster = self._routing_cluster()
        detailed = cluster.moe_balance_type == "xcpd" or bool(self.config.routing_stats_path)
        cluster.routing_stats = RoutingStats(cluster.num_experts, detailed)

    def _finish_epoch_phase(self, epoch, phase, loss=None):
        cluster = self._routing_cluster()
        stats = cluster.routing_stats
        cluster.routing_stats = None
        metrics = stats.summary()
        prefix = f"SEER routing epoch={epoch} phase={phase} tokens={metrics['tokens']}"
        if not metrics["tokens"]:
            print(prefix)
        else:
            shares = " ".join(
                f"{i}={metrics[f'active_{i}_ratio']:.6%}"
                for i in range(1, cluster.num_experts + 1)
            )
            print(
                f"{prefix} mean={metrics['mean_active_experts']:.6f} "
                f"min={metrics['min_active_experts']} max={metrics['max_active_experts']} {shares}"
            )
            if stats.detailed:
                self._log_routing_metrics(epoch, phase, cluster, metrics)
        if loss is not None:
            print(f"SEER validation_loss {loss:.12g}")

    def _log_routing_metrics(self, epoch, phase, cluster, metrics):
        row = {
            "epoch": epoch,
            "phase": phase,
            "horizon": self.config.pred_len,
            "routing_type": cluster.routing_mode,
            "num_experts": cluster.num_experts,
            "k": cluster.k if cluster.routing_mode == "topk" else None,
            "top_p": cluster.top_p if cluster.routing_mode == "topp" else None,
            "moe_balance_type": cluster.moe_balance_type,
            "xcpd_balance_weight": cluster.xcpd_balance_weight,
            "xcpd_balance_eps": cluster.xcpd_balance_eps,
            **metrics,
            "applied_aux_loss": metrics["aux_loss"] if phase == "train" else 0.0,
        }
        print("SEER routing_stats " + " ".join(
            f"{key}={value}" for key, value in row.items() if value is not None
        ))
        if self.config.routing_stats_path:
            path = Path(self.config.routing_stats_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            mode = "a" if self._stats_started else "x"
            with path.open(mode, newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                if not self._stats_started:
                    writer.writeheader()
                writer.writerow(row)
            self._stats_started = True

    def save_checkpoint(self, model):
        checkpoint = super().save_checkpoint(model)
        if self.config.checkpoint_path:
            path = Path(self.config.checkpoint_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            torch.save(checkpoint, temporary)
            temporary.replace(path)
        return checkpoint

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
                  - 'additional_loss': The complete routing auxiliary loss during training.
        """
        # SEERModel's forward pass requires 'input' and 'input_mark'.
        output, aux_loss = self.model(input, input_mark)

        # The training loop in the base class expects a dictionary.
        # It will use 'output' to calculate the primary loss (e.g., MSE, MAE)
        # and add 'additional_loss' to it.
        # We call .mean() on the additional loss to ensure it's a scalar,
        # consistent with the original implementation's logic.
        out_loss = {"output": output}
        if self.model.training:
            out_loss["additional_loss"] = aux_loss.mean()
        return out_loss
