"""
SMC Institutional Strategy - Version 1 (Original Breakout)
"""
import pandas as pd
import pandas_ta as ta
import numpy as np
from pybroker_trainer.strategy_sdk import BaseStrategy

class SMCStrategyV1(BaseStrategy):
    @staticmethod
    def define_parameters():
        return {
            'swing_length': {'type': 'int', 'default': 5, 'tuning_range': (3, 10)},
            'risk_per_trade_pct': {'type': 'float', 'default': 0.02, 'tuning_range': (0.01, 0.05)},
            'atr_period': {'type': 'int', 'default': 14, 'tuning_range': (10, 30)},
            'initial_stop_atr_multiplier': {'type': 'float', 'default': 2.0, 'tuning_range': (1.0, 3.0)}, 
            'vwap_length': {'type': 'int', 'default': 20, 'tuning_range': (10, 50)},
        }

    @property
    def is_ml_strategy(self) -> bool:
        return False

    def get_feature_list(self) -> list[str]:
        return []

    def add_strategy_specific_features(self, data: pd.DataFrame) -> pd.DataFrame:
        length = self.params['swing_length']
        window_size = 2 * length + 1
        high_max = data['high'].rolling(window=window_size, center=True).max()
        low_min = data['low'].rolling(window=window_size, center=True).min()
        
        data['is_ph'] = (data['high'] == high_max)
        data['is_pl'] = (data['low'] == low_min)

        trends = []
        trend = 0
        last_high = np.nan
        last_low = np.nan
        close_arr = data['close'].values
        high_arr = data['high'].values
        low_arr = data['low'].values
        is_ph_arr = data['is_ph'].values
        is_pl_arr = data['is_pl'].values
        n = len(data)
        trend_arr = np.zeros(n)
        signal_arr = np.zeros(n)
        
        for i in range(length, n):
            p = i - length
            if is_ph_arr[p]:
                last_high = high_arr[p]
            if is_pl_arr[p]:
                last_low = low_arr[p]
            curr_close = close_arr[i]
            curr_signal = 0
            
            if trend == 0:
                 if not np.isnan(last_high) and curr_close > last_high:
                     trend = 1
                 elif not np.isnan(last_low) and curr_close < last_low:
                     trend = -1
            
            if trend == 1 and not np.isnan(last_low) and curr_close < last_low:
                trend = -1
                curr_signal = -1
            elif trend == -1 and not np.isnan(last_high) and curr_close > last_high:
                trend = 1
                curr_signal = 1
            
            trend_arr[i] = trend
            signal_arr[i] = curr_signal

        data['trend'] = trend_arr
        data['smc_signal'] = signal_arr
        
        return data

    def get_setup_mask(self, data: pd.DataFrame) -> pd.Series:
        buy_signal = (data['smc_signal'] == 1)
        # Original V1 had no VWAP or a simple VWMA condition
        return buy_signal
