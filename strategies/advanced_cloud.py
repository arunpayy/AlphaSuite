
import pandas as pd
import pandas_ta as ta
from pybroker_trainer.strategy_sdk import BaseStrategy

class AdvancedCloudStrategy(BaseStrategy):
    @staticmethod
    def define_parameters():
        return {
            'vwap_anchor': {'type': 'str', 'default': 'D'}, # Daily VWAP
            'vwap_std': {'type': 'float', 'default': 1.0},
            'cloud_fast': {'type': 'int', 'default': 20},
            'cloud_slow': {'type': 'int', 'default': 50},
            'risk_per_trade_pct': {'type': 'float', 'default': 0.05}, 
            'atr_period': {'type': 'int', 'default': 14},
            'initial_stop_atr_multiplier': {'type': 'float', 'default': 1.5}, 
        }

    @property
    def is_ml_strategy(self) -> bool:
        return False

    def get_feature_list(self) -> list[str]:
        return []

    def add_strategy_specific_features(self, data: pd.DataFrame) -> pd.DataFrame:
        # 1. VWAP + Bands
        # Note: pandas_ta vwap requires datetime index usually, 
        # but here we pass proper columns.
        if 'date' in data.columns:
            data.set_index('date', inplace=True, drop=False)
            
        data['vwap'] = ta.vwap(data['high'], data['low'], data['close'], data['volume'], anchor=self.params['vwap_anchor'])
        
        # Calculate Rolling Std Dev for Bands (Approximation of VWAP Bands)
        # Real VWAP bands use variance from the anchor. 
        # For simplicity/speed in custom stream, we might use ATR or rolling std.
        # But let's try to calculate deviation from VWAP if possible or use a proxy.
        # Proxy: VWAP +/- ATR * N creates effective bands relative to volatility.
        # Or standard deviation of (Close - VWAP).
        
        # Let's use Standard Deviation of Price relative to VWAP
        rolling_std = data['close'].rolling(window=self.params['cloud_slow']).std()
        data['vwap_upper'] = data['vwap'] + (rolling_std * self.params['vwap_std'])
        data['vwap_lower'] = data['vwap'] - (rolling_std * self.params['vwap_std'])
        
        # 2. Cloud MA (Ribbon)
        # Using EMA Fast vs Slow
        data['ema_fast'] = ta.ema(data['close'], length=self.params['cloud_fast'])
        data['ema_slow'] = ta.ema(data['close'], length=self.params['cloud_slow'])
        
        data.reset_index(drop=True, inplace=True)
        return data

    def get_setup_mask(self, data: pd.DataFrame) -> pd.Series:
        # Returns: 1 (Long), -1 (Short), 0 (Neutral)
        
        # Logic: 
        # Long: Price > Upper VWAP Band AND Fast EMA > Slow EMA (Green Cloud)
        # Short: Price < Lower VWAP Band AND Fast EMA < Slow EMA (Red Cloud)
        
        # Cloud Condition
        green_cloud = (data['ema_fast'] > data['ema_slow'])
        red_cloud = (data['ema_fast'] < data['ema_slow'])
        
        # VWAP Condition (Momentum Confirmation)
        above_vwap = (data['close'] > data['vwap_upper'])
        below_vwap = (data['close'] < data['vwap_lower'])

        # Signals
        long_signal = green_cloud & above_vwap
        short_signal = red_cloud & below_vwap
        
        signal = pd.Series(0, index=data.index)
        signal[long_signal] = 1
        signal[short_signal] = -1
        
        return signal
