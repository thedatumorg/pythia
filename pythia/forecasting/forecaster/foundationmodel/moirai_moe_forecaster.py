import lightning as L
import torch
from omegaconf import DictConfig
from torch.utils.data import Dataset, DistributedSampler
from torch.utils._pytree import tree_map
from functools import partial
import numpy as np
import pandas as pd
from typing import Optional, Callable
from hydra.utils import instantiate
from uni2ts.data.loader import DataLoader
from uni2ts.model.moirai_moe import MoiraiMoEModule, MoiraiMoEForecast

from .deeplearning_base import FoundationModelForecaster
from ...utils.frame import long_to_wide
from ..base import register
import logging

logger = logging.getLogger(__name__)


class DataModule(L.LightningDataModule):
    """
        Adapted from https://github.com/SalesforceAIResearch/uni2ts/blob/main/cli/train.py
    """
    def __init__(
        self,
        cfg: DictConfig,
        train_dataset: Dataset,
        val_dataset: Optional[Dataset | list[Dataset]],
    ):
        super().__init__()
        self.cfg = cfg
        self.train_dataset = train_dataset

        if val_dataset is not None:
            self.val_dataset = val_dataset
            self.val_dataloader = self._val_dataloader

    @staticmethod
    def get_dataloader(
        dataset: Dataset,
        dataloader_func: Callable[..., DataLoader],
        shuffle: bool,
        world_size: int,
        batch_size: int,
        num_batches_per_epoch: Optional[int] = None,
    ) -> DataLoader:
        sampler = (
            DistributedSampler(
                dataset,
                num_replicas=None,
                rank=None,
                shuffle=shuffle,
                seed=0,
                drop_last=False,
            )
            if world_size > 1
            else None
        )
        return dataloader_func(
            dataset=dataset,
            shuffle=shuffle if sampler is None else None,
            sampler=sampler,
            batch_size=batch_size,
            num_batches_per_epoch=num_batches_per_epoch,
        )

    def train_dataloader(self) -> DataLoader:
        return self.get_dataloader(
            self.train_dataset,
            instantiate(self.cfg.train_dataloader, _partial_=True),
            self.cfg.train_dataloader.shuffle,
            self.trainer.world_size,
            self.train_batch_size,
            num_batches_per_epoch=self.train_num_batches_per_epoch,
        )

    def _val_dataloader(self) -> DataLoader | list[DataLoader]:
        return tree_map(
            partial(
                self.get_dataloader,
                dataloader_func=instantiate(self.cfg.val_dataloader, _partial_=True),
                shuffle=self.cfg.val_dataloader.shuffle,
                world_size=self.trainer.world_size,
                batch_size=self.val_batch_size,
                num_batches_per_epoch=None,
            ),
            self.val_dataset,
        )

    @property
    def train_batch_size(self) -> int:
        return self.cfg.train_dataloader.batch_size // (
            self.trainer.world_size * self.trainer.accumulate_grad_batches
        )

    @property
    def val_batch_size(self) -> int:
        return self.cfg.val_dataloader.batch_size // (
            self.trainer.world_size * self.trainer.accumulate_grad_batches
        )

    @property
    def train_num_batches_per_epoch(self) -> int:
        if self.cfg.train_dataloader.num_batches_per_epoch is not None:  # Pretraining
            return (
                self.cfg.train_dataloader.num_batches_per_epoch
                * self.trainer.accumulate_grad_batches
            )

        else:  # Fine-tuning
            return None
@register("moirai_moe")
class MoiraiMoeForecaster(FoundationModelForecaster):
    """
    Moirai-MoE — Moirai with sparse mixture-of-experts layers (zero-shot).

    Overview:
        Replaces dense feed-forward layers with token-level mixture-of-experts, so different experts
        specialise in different series patterns. Pretrained weights are loaded from Hugging Face
        (``Salesforce/moirai-moe-1.0-R-{moirai_size}``); channels are processed in chunks of
        ``channel_chunk_size``.

    Parameters
    ----------
    num_features : int, optional
        Number of channels per series.
    seq_len : int, default=200
        Length of the input (look-back) window.
    pred_len : int, default=20
        Forecast horizon.
    label_len : int, default=0
        Length of the decoder start-token segment; unused by models without a decoder.
    device : str, optional
        Torch device such as ``"cuda:0"`` or ``"cpu"``; chosen automatically if ``None``.
    model_config : dict, optional
        Model hyperparameters. Supported keys (default in brackets when the code sets one):
        - learning_rate [0.001]
        - num_epochs [1]
        - batch_size [32]
        - patience [3]
        - channel_chunk_size [64]
        - fcst_type ["point"]
        - moirai_size
    dataset_config : dict, optional
        Dataset information, e.g. ``frequency`` (pandas offset alias used for the
        seasonal period and future timestamps). ``None`` is treated as ``{}``.
    inverse : bool, default=False
        Whether to inverse-transform normalised outputs back to the original scale.
    sampling : str, default="none"
        Sampling strategy for training windows.
    sampling_rate : float, default=1.0
        Fraction of training windows kept when a sampling strategy is used.
    verbose : bool, default=True
        Whether to log training and evaluation progress.
    random_state : int, default=42
        Random seed for reproducibility.
    """

    _tags = {"python_dependencies": ["hydra-core", "lightning", "omegaconf", "uni2ts"], "capability:probabilistic": True}

    def __init__(self,
                 num_features: int,
                 seq_len: int = 200,
                 pred_len: int = 20,
                 label_len: int = 0,
                 device: Optional[str] = None,
                 model_config: Optional[dict] = None,
                 dataset_config: Optional[dict] = None,
                 inverse: bool = False,
                 sampling: str = "none",
                 sampling_rate: float = 1.0,
                 verbose: bool = True,
                 random_state: int = 42):
        self.num_features = num_features
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.label_len = label_len
        self.verbose = verbose
        self.inverse = inverse
        self.sampling = sampling
        self.sampling_rate = sampling_rate
        self.random_state = random_state

        self.device = torch.device(device) if device is not None else (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )

        # model config
        # class defaults, overridden by configs/model_config.json and then by the keys passed in model_config
        self.model_config = self._resolve_model_config({ 
            "model": "moirai_moe",
            "task_name": "long_term_forecast",
            "moirai_size": "small",
            "patch_size": 8,
            "num_samples": 100,
            "batch_size": 32,
            "feat_dynamic_real_dim": 0,
            "past_feat_dynamic_real_dim": 0
        }, model_config)
        self.dataset_config = dataset_config or {}
        self.target_col = (self.dataset_config.get("target", "0"))
        self.is_univariate = bool(self.dataset_config.get("isUnivariate", True))
        self.results = None

        if self.verbose:
            logger.debug(f"Using device: {self.device}")

        self.model = self._initialize_model()

    def _initialize_model(self):
        mc = self.model_config
        self.freq = self.dataset_config.get("frequency", "t")
        context_length = self.seq_len    
        patch_size = mc["patch_size"]

        module = MoiraiMoEModule.from_pretrained(f"Salesforce/moirai-moe-1.0-R-{mc['moirai_size']}")
        channel_chunk_size = mc.get("channel_chunk_size", 64)
        self._moirai = MoiraiMoEForecast(
            module=module,
            prediction_length=self.pred_len,
            context_length=context_length,
            patch_size=patch_size,
            num_samples=mc["num_samples"],
            target_dim=min(channel_chunk_size, self.num_features),
            feat_dynamic_real_dim=mc["feat_dynamic_real_dim"],
            past_feat_dynamic_real_dim=mc["past_feat_dynamic_real_dim"],
        ).to(self.device)

        self._predictor = self._moirai.create_predictor(batch_size=mc["batch_size"])
        self._target_dim = min(channel_chunk_size, self.num_features)
        self.scaler = None
        self.learning_rate = self.model_config.setdefault("learning_rate", 0.001)
        self.num_epochs = self.model_config.setdefault("num_epochs", 1)
        self.batch_size = self.model_config.setdefault("batch_size", 32)
        self.patience = self.model_config.setdefault("patience", 3)
        self.freq = self.dataset_config.setdefault("frequency", 't')
        return self._moirai

    def fit(self, data_df, val_ratio: float = 0.25, norm: bool = True, rolling_strategy=None):
        pass

    def _repeat_pad_channels(self, x_chunk: torch.Tensor, target_dim):
        real_dim = x_chunk.shape[-1]
        if real_dim == target_dim:
            # no need to repeat/pad
            return x_chunk
        if real_dim > target_dim:
            raise ValueError(f"real_dim={real_dim} > target_dim={target_dim}")
        pad_dim = target_dim - real_dim
        repeat_idx = torch.arange(pad_dim, device=x_chunk.device) % real_dim
        pad = x_chunk.index_select(dim=-1, index=repeat_idx)

        if self.verbose:
            logger.debug(f"🥶🥶🥶 [moirai_moe] Repeating channels from {real_dim} to {target_dim} by index {repeat_idx}")

        return torch.cat([x_chunk, pad], dim=-1)

    def _make_prediction(self, batch_x, with_quantiles=False):
        batch_size, seq_len, n_channels = batch_x.shape
        channel_chunk_size = int(self.model_config.get("channel_chunk_size", 64))

        if n_channels <= channel_chunk_size:
            if self.verbose:
                logger.debug(f"[moirai_moe] Single chunk prediction with {n_channels} channels (no chunking needed)")
            past_target = batch_x[:, -self.seq_len:, :]  # (B, L, D)
            past_observed_target = torch.ones_like(
                past_target, dtype=torch.bool, device=self.device
            )
            past_is_pad = torch.zeros(
                (batch_size, self.seq_len), dtype=torch.bool, device=self.device
            )
            pred_samples = self.model(
                past_target=past_target,
                past_observed_target=past_observed_target,
                past_is_pad=past_is_pad,
            )
            fcst_type = self.model_config.get("fcst_type", "point")
            pred = self._fetch_result(pred_samples, fcst_type=fcst_type)
            if with_quantiles:
                q = self._quantiles_from_samples(pred_samples.detach().float().cpu().numpy(), axis=1)
                return pred, (q[:, :, None, :] if q.ndim == 3 else q)
            return pred

        fcst_type = self.model_config.get("fcst_type", "point")
        preds_by_chunk, q_by_chunk = [], []
        for c_start in range(0, n_channels, channel_chunk_size):
            c_end = min(c_start + channel_chunk_size, n_channels)
            x_chunk = batch_x[:, -self.seq_len:, c_start:c_end]
            real_chunk_dim = x_chunk.shape[-1]
            x_chunk = self._repeat_pad_channels(x_chunk, channel_chunk_size)
            chunk = x_chunk.to(self.device).float()
            past_observed_target = torch.ones_like(
                chunk, dtype=torch.bool, device=self.device
            )

            past_is_pad = torch.zeros(
                (chunk.shape[0], chunk.shape[1]),
                dtype=torch.bool,
                device=self.device,
            )
            pred_samples = self.model(
                past_target=chunk,
                past_observed_target=past_observed_target,
                past_is_pad=past_is_pad,
            )
            pred = self._fetch_result(pred_samples, fcst_type=fcst_type)
            if with_quantiles:
                q_chunk = self._quantiles_from_samples(pred_samples.detach().float().cpu().numpy(), axis=1)
                if q_chunk.ndim == 3:  # univariate output (B, H, Q)
                    q_chunk = q_chunk[:, :, None, :]
                q_by_chunk.append(q_chunk[:, :, :real_chunk_dim])

            if self.verbose:
                logger.debug(f"[moirai_moe] chunk [{c_start}:{c_end}] pred shape: {pred.shape}")

            # remove padded/repeated channels
            pred = pred[:, :, :real_chunk_dim]
            preds_by_chunk.append(pred.detach().cpu())
            del chunk, past_observed_target, past_is_pad, pred_samples, pred
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        output = torch.cat(preds_by_chunk, dim=-1)
        if with_quantiles:
            return output, np.concatenate(q_by_chunk, axis=2)
        return output



    def _fetch_result(self, prediction, fcst_type="point"):
        """Fetch forecasting result from raw Moirai samples."""

        if fcst_type in ["point", "mean"]:
            output = prediction.mean(dim=1)  # (B, H, D)

        elif fcst_type == "median":
            output = prediction.median(dim=1).values  # (B, H, D)

        elif fcst_type in ["prob", "probalistic"]:
            output = [
                prediction.quantile(q=q, dim=1)  # each: (B, H, D)
                for q in np.linspace(0.1, 0.9, 9)
            ]
        else:
            raise ValueError(
                f"Unsupported fcst_type={fcst_type}. "
                f"Choose from ['point', 'mean', 'median', 'prob', 'probalistic']."
            )

        return output
    

    def predict(self, context_df: pd.DataFrame, return_type: str = "dataframe"):
        return_type = return_type.lower()
        # Use the same loader as your other models
        test_loader = self._prepare_test_data(context_df)

        if self.verbose:
            logger.debug(f"X_test: {self.X_test.shape} | y_test: {self.y_test.shape} | "
                f"X_mark_test: {self.X_mark_test.shape} | y_mark_test: {self.y_mark_test.shape} | "
                f"fcts: {self.fcts_test.shape} | win_ids: {self.window_ids_test.shape}")

        L, H = self.seq_len, self.pred_len

        preds_list, trues_list, q_list = [], [], []

        self.model.eval()  # self.model is the Moirai forecaster created in _initialize_model
        with torch.no_grad():
            for batch_x, batch_y, batch_x_mark, batch_y_mark in test_loader:
                # Inputs (B, L, D)
                batch_x = batch_x.to(self.device).float()
                batch_y = batch_y.to(self.device).float()

                if self.quantiles:
                    pred, q_out = self._make_prediction(batch_x, with_quantiles=True)
                    q_list.append(self._inverse_quantiles(q_out[:, -H:]))
                else:
                    pred = self._make_prediction(batch_x)

                if pred.ndim == 2:
                    pred = pred.unsqueeze(-1)

                # Align ground truth to last H (match Crossformer)
                true = batch_y[:, -H:, :]
                if true.ndim == 2:
                    true = true.unsqueeze(-1)

                # -> numpy
                pred = pred.detach().cpu().numpy()
                true = true.detach().cpu().numpy()

                # Optional inverse scaling (parity with your other models)
                if self.scaler and self.inverse:
                    shape = true.shape
                    if pred.shape[-1] != true.shape[-1]:
                        pred = np.tile(pred, [1, 1, int(true.shape[-1] / pred.shape[-1])])
                    pred = self.scaler.inverse_transform(pred.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    true = self.scaler.inverse_transform(true.reshape(shape[0] * shape[1], -1)).reshape(shape)

                preds_list.append(pred)
                trues_list.append(true)

        # Concatenate batches -> (N, H, D)
        preds = np.concatenate(preds_list, axis=0)
        trues = np.concatenate(trues_list, axis=0)

        # Flatten batch if the dataset provided extra batch dims (parity with your reshape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])

        q_arr = np.concatenate(q_list, axis=0).astype(np.float32) if self.quantiles else None
        if return_type == "array":
            return (preds.astype(np.float32), q_arr) if self.quantiles else preds.astype(np.float32)

        elif return_type == "dataframe":
            # Build a wide dataframe over your precomputed future_df_all
            future_df_pred = self.future_df_all.copy()
            # Expecting univariate here; if multivariate, you’ll need one column per variate
            future_df_pred["data"] = preds.flatten()
            future_df_pred = long_to_wide(future_df_pred)
            if self.quantiles:
                future_df_pred = self._with_quantile_columns(future_df_pred, self.future_df_all, q_arr)
            return future_df_pred

        else:
            assert return_type in ["array", "dataframe"]



    def rolling_predict(self, data_df: pd.DataFrame, rolling_strategy=None, norm: bool = False, return_type: str = "array"):
        self.rolling_strategy = rolling_strategy
        self.norm = norm

        # Use base class window preparation
        test_loader = self._prepare_test_data_rolling(data_df)

        if self.verbose:
            logger.debug(f"X_test: {self.X_test.shape} | y_test: {self.y_test.shape} | "
                f"X_mark_test: {self.X_mark_test.shape} | y_mark_test: {self.y_mark_test.shape} | "
                f"fcts: {self.fcts_test.shape} | win_ids: {self.window_ids_test.shape}")

        L, H = self.seq_len, self.pred_len
        D = self.num_features

        preds_list, trues_list, q_list = [], [], []

        self._moirai.eval()
        with torch.no_grad():
            for batch_x, batch_y, _, _ in test_loader:
                # Prepare inputs
                batch_x: torch.Tensor = batch_x.to(self.device).float()
                batch_y: torch.Tensor = batch_y.to(self.device).float()

                if self.quantiles:
                    pred, q_out = self._make_prediction(batch_x, with_quantiles=True)
                    q_list.append(np.asarray(q_out)[:, -H:])
                else:
                    pred = self._make_prediction(batch_x)

                if pred.ndim == 2:
                    pred = pred.unsqueeze(-1)
                true = batch_y[:, -H:, :]
                if true.ndim == 2:
                    true = true.unsqueeze(-1)

                pred = pred.detach().cpu().numpy()
                true = true.detach().cpu().numpy()
                preds_list.append(pred)
                trues_list.append(true)

        preds = np.concatenate(preds_list, axis=0)  # (N, H, D)
        trues = np.concatenate(trues_list, axis=0)  # (N, H, D)

        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])

        if self.verbose:
            logger.debug(f"[moirai_moe] Predictions shape: {preds.shape}, True values shape: {trues.shape}")

        if self.quantiles:
            # kept for every return_type, so dataframe callers (the benchmark pipeline) can read it
            self.last_quantile_preds_ = np.concatenate(q_list, axis=0).astype(np.float32)
        if return_type == "array":
            if self.quantiles:
                return preds.astype(np.float32), trues.astype(np.float32), self.last_quantile_preds_
            return preds.astype(np.float32), trues.astype(np.float32)

        N, _, C = preds.shape
        if getattr(self, "feat_col_name", None) is None:
            self.feat_col_name = [f"f{c}" for c in range(C)]

        P = np.transpose(preds, (0, 2, 1))
        T = np.transpose(trues, (0, 2, 1))

        pred_data = {"id": self.window_ids_test, "fct": pd.to_datetime(self.fcts_test)}
        true_data = {"id": self.window_ids_test, "fct": pd.to_datetime(self.fcts_test)}
        for j, name in enumerate(self.feat_col_name):
            pred_data[name] = [P[i, j, :].astype(np.float32).tolist() for i in range(N)]
            true_data[name] = [T[i, j, :].astype(np.float32).tolist() for i in range(N)]

        pred_df = pd.DataFrame(pred_data)
        true_df = pd.DataFrame(true_data)
        return pred_df, true_df


