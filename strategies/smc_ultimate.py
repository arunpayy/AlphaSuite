"""
SMC Ultimate Institutional Strategy - Unified Variant
Integrates Baseline, VWAP-AND, and VWAP-OR logic into a single system.
"""
import pandas as pd
import pandas_ta as ta
import numpy as np
from pybroker_trainer.strategy_sdk import BaseStrategy

class SMCUltimateStrategy(BaseStrategy):
    @staticmethod
    def define_parameters():
        return {
            'swing_length': {'type': 'int', 'default': 5, 'tuning_range': (3, 20)},
            'risk_per_trade_pct': {'type': 'float', 'default': 0.02, 'tuning_range': (0.01, 0.05)},
            'atr_period': {'type': 'int', 'default': 14, 'tuning_range': (10, 30)},
            'initial_stop_atr_multiplier': {'type': 'float', 'default': 2.0, 'tuning_range': (1.0, 4.0)}, 
            'vwap_length': {'type': 'int', 'default': 20, 'tuning_range': (10, 50)},
            'vwap_filter_mode': {'type': 'str', 'default': 'none', 'choices': ['none', 'and', 'or']},
            'vwap_std_multiplier': {'type': 'float', 'default': 1.0, 'tuning_range': (0.5, 3.0)},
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
        
        # VWAP & Std Dev Calculations
        vwap_length = self.params.get('vwap_length', 20)
        cv = data['close'] * data['volume']
        data['vwap'] = cv.rolling(window=vwap_length).sum() / data['volume'].rolling(window=vwap_length).sum()
        
        pv_diff_sq = data['volume'] * (data['close'] - data['vwap'])**2
        vwap_var = pv_diff_sq.rolling(window=vwap_length).sum() / data['volume'].rolling(window=vwap_length).sum()
        data['vwap_std'] = np.sqrt(vwap_var)
        
        mult = self.params.get('vwap_std_multiplier', 1.0)
        data['vwap_upper'] = data['vwap'] + (mult * data['vwap_std'])
        data['vwap_lower'] = data['vwap'] - (mult * data['vwap_std'])
        
        return data

    def get_setup_mask(self, data: pd.DataFrame) -> pd.Series:
        signal = data['smc_signal'].copy()
        mode = self.params.get('vwap_filter_mode', 'none').lower()
        
        if mode == 'none':
            # Baseline behavior (Long-only for V1 parity)
            return (signal == 1).astype(int)
            
        elif mode == 'and':
            # Conservative: Long (>VWAP AND >Lower), Short (<VWAP AND <Upper)
            long_filter = (data['close'] > data['vwap']) & (data['close'] > data['vwap_lower'])
            short_filter = (data['close'] < data['vwap']) & (data['close'] < data['vwap_upper'])
            
        elif mode == 'or':
            # Aggressive: Long (>VWAP OR >Lower), Short (<VWAP OR <Upper)
            long_filter = (data['close'] > data['vwap']) | (data['close'] > data['vwap_lower'])
            short_filter = (data['close'] < data['vwap']) | (data['close'] < data['vwap_upper'])
            
        # Apply Filters
        signal.loc[(signal == 1) & ~long_filter] = 0
        signal.loc[(signal == -1) & ~short_filter] = 0
        
        return signal
