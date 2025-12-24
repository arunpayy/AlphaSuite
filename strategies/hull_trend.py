
import pandas as pd
import pandas_ta as ta
from pybroker_trainer.strategy_sdk import BaseStrategy

class HullTrendStrategy(BaseStrategy):
    @staticmethod
    def define_parameters():
        return {
            'hma_length': {'type': 'int', 'default': 50, 'tuning_range': (20, 100)},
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
        # THMA (Triple Hull Moving Average)
        # Logic: TEMA applied to HMA to reduce lag further/smooth.
        # THMA = 3*HMA1 - 3*HMA2 + HMA3
        
        hma_len = self.params['hma_length']
        
        # 1. HMA Level 1
        hma1 = ta.hma(data['close'], length=hma_len)
        
        # 2. HMA Level 2 (of HMA1)
        hma2 = ta.hma(hma1, length=hma_len)
        
        # 3. HMA Level 3 (of HMA2)
        hma3 = ta.hma(hma2, length=hma_len)
        
        # 4. THMA Calculation
        data['hma'] = (3 * hma1) - (3 * hma2) + hma3
        
        # Note: We overwrite 'hma' column so get_setup_mask logic (close > hma) remains valid
        # effectively making the strategy trade on THMA.
        
        return data

    def get_setup_mask(self, data: pd.DataFrame) -> pd.Series:
        # Returns: 1 (Long), -1 (Short), 0 (Neutral)
        
        # Pure Trend Following:
        # Long if Close > HMA
        # Short if Close < HMA
        
        long_condition = (data['close'] > data['hma'])
        short_condition = (data['close'] < data['hma'])
        
        signal = pd.Series(0, index=data.index)
        signal[long_condition] = 1
        signal[short_condition] = -1
        
        # Note: In the runner, we handle "Entry" on specific crossovers or state changes.
        # Here we return the STATE.
        
        return signal
