"""
NanoBanana Strategy (AlphaSuite Port)
Core Logic:
- Trend Filter: Price > HMA
- Dip Entry: EWO < 0 (Pullback) AND RMI < 30 (Oversold)
- Exit: Dynamic (here simplified to ATR Trailing)
"""
import pandas as pd
import pandas_ta as ta
import numpy as np
from pybroker_trainer.strategy_sdk import BaseStrategy

class NanoBananaStrategy(BaseStrategy):
    @staticmethod
    def define_parameters():
        return {
            'hma_length': {'type': 'int', 'default': 50, 'tuning_range': (20, 100)},
            'ewo_fast': {'type': 'int', 'default': 5, 'tuning_range': (3, 10)},
            'ewo_slow': {'type': 'int', 'default': 35, 'tuning_range': (20, 60)},
            'rmi_length': {'type': 'int', 'default': 14, 'tuning_range': (10, 30)},
            'rmi_momentum': {'type': 'int', 'default': 3, 'tuning_range': (1, 10)}, # Momentum shift for RMI
            'rmi_oversold': {'type': 'int', 'default': 30, 'tuning_range': (10, 40)},
            
            # Risk Management
            'risk_per_trade_pct': {'type': 'float', 'default': 0.05}, # INCREASED TO 5% per User Request
            'atr_period': {'type': 'int', 'default': 14},
            'initial_stop_atr_multiplier': {'type': 'float', 'default': 2.0}, 
            'trailing_stop_atr_multiplier': {'type': 'float', 'default': 3.0},
        }

    @property
    def is_ml_strategy(self) -> bool:
        return False

    def get_feature_list(self) -> list[str]:
        return []

    def add_strategy_specific_features(self, data: pd.DataFrame) -> pd.DataFrame:
        
        # 1. HMA Trend
        hma_len = self.params['hma_length']
        data['hma'] = ta.hma(data['close'], length=hma_len)
        
        # 2. EWO (Elliott Wave Oscillator)
        # EWO = SMA(fast) - SMA(slow) of (High+Low)/2
        hl2 = (data['high'] + data['low']) / 2
        sma_fast = ta.sma(hl2, length=self.params['ewo_fast'])
        sma_slow = ta.sma(hl2, length=self.params['ewo_slow'])
        data['ewo'] = sma_fast - sma_slow
        
        # 3. RMI (Relative Momentum Index)
        # RMI is RSI but using momentum(n) instead of change(1).
        # RMI = RSI(Momentum(m), length)
        mom_len = self.params['rmi_momentum']
        rmi_len = self.params['rmi_length']
        
        # Calculate Momentum: Price - Price(n)
        data['momentum'] = data['close'].diff(mom_len)
        
        # RMI Calculation manually (RSI of Momentum)
        # Gains: positive momentum, Losses: abs(negative momentum)
        # This is strictly "RSI of Momentum" which approximates RMI logic.
        # Alternatively, use ta.rsi on the momentum series? No, RSI logic is specifically on Up/Down moves.
        # Let's implement standard RSI logic on the 'momentum' series.
        
        up = data['momentum'].clip(lower=0)
        down = -1 * data['momentum'].clip(upper=0)
        
        # EMA for wilder's smoothing (standard RSI)
        ma_up = up.ewm(com=rmi_len - 1, adjust=True, min_periods=rmi_len).mean()
        ma_down = down.ewm(com=rmi_len - 1, adjust=True, min_periods=rmi_len).mean()
        
        rsi = ma_up / (ma_up + ma_down) * 100
        data['rmi'] = rsi.fillna(50) # Neutral fill
        
        return data

    def get_setup_mask(self, data: pd.DataFrame) -> pd.Series:
        # Returns: 1 (Long), -1 (Short), 0 (Neutral)
        
        # 1. Trend Filter
        trend_up = (data['close'] > data['hma'])
        trend_down = (data['close'] < data['hma'])
        
        # 2. Dip Entry (Long) / Rally Entry (Short)
        pullback_down = (data['ewo'] < 0) # Pullback in Uptrend
        pullback_up = (data['ewo'] > 0)   # Rally in Downtrend
        
        # 3. Oversold/Overbought
        oversold = (data['rmi'] < self.params['rmi_oversold'])
        overbought = (data['rmi'] > (100 - self.params['rmi_oversold']))
        
        # Signals
        long_signal = trend_up & pullback_down & oversold
        short_signal = trend_down & pullback_up & overbought
        
        # Combine into single signal series
        signal = pd.Series(0, index=data.index)
        signal[long_signal] = 1
        signal[short_signal] = -1
        
        return signal
