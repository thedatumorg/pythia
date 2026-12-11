from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Optional, Literal, Any
import math
import pandas as pd
import logging

logger = logging.getLogger(__name__)

ScalerType = Literal["standard", "minmax", "robust", "none", "false"]


@dataclass
class MultiSeriesNormalizer:
    """
    Multi-series normalizer (per id):
      - For each id: pivot to wide (date × features), fit scaler on TRAIN rows only,
        then transform ALL rows (train+val+test).
      - One scaler per id (features normalized jointly).
      - Overwrites the original `data_col` in the returned DataFrame.
    """
    scaler_type: ScalerType = "standard"
    id_col: str = "id"
    date_col: str = "date"
    feat_col: str = "cols"
    data_col: str = "data"

    _scalers: Dict[str, Any] = field(default_factory=dict)
    _fitted: bool = False

    def fit_transform(
        self,
        df: pd.DataFrame,
        *,
        train_ratio: float,
        copy: bool = True,
    ) -> pd.DataFrame:
        if copy:
            df = df.copy()
        df = self._validate_schema(df)

        df = df.sort_values([self.id_col, self.date_col, self.feat_col]).reset_index(drop=True)
        out_frames = []
        self._scalers.clear()

        for sid, g_id in df.groupby(self.id_col, sort=False):
            wide = self._to_wide(g_id)
            if wide.empty:
                raise ValueError(f"Empty wide pivot for series id={sid}. Check input data.")

            cutoff = self._train_cutoff(wide, train_ratio)
            train_block = wide.iloc[:cutoff, :]

            scaler = self._new_scaler()
            if scaler is not None:
                scaler.fit(train_block.to_numpy())
                self._scalers[str(sid)] = scaler
                norm_all = pd.DataFrame(
                    scaler.transform(wide.to_numpy()),
                    index=wide.index, columns=wide.columns,
                )
            else:
                self._scalers[str(sid)] = None
                norm_all = wide.copy()

            out_frames.append(self._to_long(norm_all, sid))

        out = pd.concat(out_frames, ignore_index=True)
        self._fitted = True
        return out

    def transform(self, df: pd.DataFrame, *, copy: bool = True) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("MultiSeriesNormalizer is not fitted. Call fit_transform() first.")
        if copy:
            df = df.copy()
        self._validate_schema(df)
        df = df.sort_values([self.id_col, self.date_col, self.feat_col]).reset_index(drop=True)

        out_frames = []
        for sid, g_id in df.groupby(self.id_col, sort=False):
            wide = self._to_wide(g_id)
            if wide.empty:
                raise ValueError(f"Empty wide pivot for series id={sid}.")
            scaler = self._get_scaler_by_id(sid)
            if scaler is not None:
                norm_all = pd.DataFrame(
                    scaler.transform(wide.to_numpy()),
                    index=wide.index, columns=wide.columns,
                )
            else:
                norm_all = wide.copy()
            out_frames.append(self._to_long(norm_all, sid))

        return pd.concat(out_frames, ignore_index=True)

    def inverse_transform(self, df_norm: pd.DataFrame, *, copy: bool = True) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("MultiSeriesNormalizer is not fitted. Call fit_transform() first.")
        if copy:
            df_norm = df_norm.copy()
        self._validate_schema(df_norm)
        df_norm = df_norm.sort_values([self.id_col, self.date_col, self.feat_col]).reset_index(drop=True)

        out_frames = []
        for sid, g_id in df_norm.groupby(self.id_col, sort=False):
            wide_norm = g_id.pivot(index=self.date_col, columns=self.feat_col, values=self.data_col).sort_index()
            if wide_norm.empty:
                raise ValueError(f"Empty normalized pivot for series id={sid}.")
            scaler = self._get_scaler_by_id(sid)
            if scaler is not None:
                wide_back = pd.DataFrame(
                    scaler.inverse_transform(wide_norm.to_numpy()),
                    index=wide_norm.index, columns=wide_norm.columns,
                )
            else:
                wide_back = wide_norm.copy()
            out_frames.append(self._to_long(wide_back, sid))

        return pd.concat(out_frames, ignore_index=True)

    # ---------------- helpers ---------------- #

    def _validate_schema(self, df: pd.DataFrame) -> None:
        for c in (self.id_col, self.date_col, self.feat_col, self.data_col):
            if c not in df.columns:
                raise ValueError(f"Required column '{c}' not found.")
        
        # If feature column itself has values equal to 'data', rename them
        if df[self.feat_col].isin([self.data_col]).any():
            logger.info(f"[Normalizer] Renaming feature 'data' → 'y' to avoid conflict with data_col")
            df = df.copy()
            df.loc[df[self.feat_col] == self.data_col, self.feat_col] = "y"

        return df


    def _new_scaler(self):
        st = str(self.scaler_type).lower()
        if st in ("none", "false"):
            return None
        if st == "standard":
            from sklearn.preprocessing import StandardScaler
            return StandardScaler()
        if st == "minmax":
            from sklearn.preprocessing import MinMaxScaler
            return MinMaxScaler()
        if st == "robust":
            from sklearn.preprocessing import RobustScaler
            return RobustScaler()
        raise ValueError(f"Unknown scaler_type: {self.scaler_type}")

    def _get_scaler_by_id(self, series_id: Any):
        return self._scalers.get(str(series_id), None)

    def _to_wide(self, g_id: pd.DataFrame) -> pd.DataFrame:
        wide = g_id.pivot(index=self.date_col, columns=self.feat_col, values=self.data_col).sort_index()
        return wide.ffill().bfill()

    @staticmethod
    def _train_cutoff(wide: pd.DataFrame, train_ratio: float) -> int:
        n = wide.shape[0]
        return max(1, min(n, int(math.floor(n * train_ratio))))

    def _to_long(self, wide: pd.DataFrame, sid: Any) -> pd.DataFrame:
        long_df = wide.reset_index().melt(
            id_vars=[self.date_col], var_name=self.feat_col, value_name=self.data_col
        )
        long_df[self.id_col] = sid
        return long_df[[self.id_col, self.date_col, self.feat_col, self.data_col]]


if __name__ == "__main__":

    # test case
    dates = pd.date_range("2020-01-01", periods=6)

    # df = pd.DataFrame({
    #     "id": ["A"] * (6*2) + ["B"] * (6*2),      # 6 dates × 2 features × 2 ids
    #     "date": list(dates) * 2 + list(dates) * 2,
    #     "cols": ["f1"]*6 + ["f2"]*6 + ["f1"]*6 + ["f2"]*6,
    #     "data": [10, 12, 14, 16, 18, 20,         # A-f1
    #             100, 110, 120, 130, 140, 150,   # A-f2
    #             10*2, 12*2, 14*2, 16*2, 18*2, 20*2,         # B-f1
    #             100*2, 110*2, 120*2, 130*2, 140*2, 150*2,   # B-f2

    #             # 20, 22, 24, 26, 28, 30,         # B-f1
    #             # 200, 210, 220, 230, 240, 250  # B-f2
    #             ],
    # })

    df = pd.DataFrame({
        "id": ["A"] * (6) + ["B"] * (6),      # 6 dates × 2 features × 2 ids
        "date": list(dates) + list(dates),
        "cols": ["data"]*12,
        "data": [10, 12, 14, 16, 18, 20,         # A-f1
                 10*2, 12*2, 14*2, 16*2, 18*2, 20*2,         # B-f1

                # 20, 22, 24, 26, 28, 30,         # B-f1
                # 200, 210, 220, 230, 240, 250  # B-f2
                ],
    })


    logger.info("=== raw data ===")
    logger.info(df.head(24))

    norm = MultiSeriesNormalizer(scaler_type="standard")

    # fit only on train (first 70% of each series), then transform all rows
    df_norm = norm.fit_transform(df, train_ratio=0.7)

    logger.info("\n=== normalized data ===")
    logger.info(df_norm.head(24))

    df_back = norm.inverse_transform(df_norm)

    logger.info("\n=== recovered (back to original scale) ===")
    logger.info(df_back.head(24))

