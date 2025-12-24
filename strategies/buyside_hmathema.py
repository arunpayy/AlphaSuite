
import pandas as pd
import pandas_ta as ta
from pybroker_trainer.strategy_sdk import BaseStrategy

class BuysideHmaThemaStrategy(BaseStrategy):
    @staticmethod
    def define_parameters():
        return {
            'thma_length': {'type': 'int', 'default': 50}, # Slow Base
            'hma_length': {'type': 'int', 'default': 50},  # Medium Base
            'cloudma_length': {'type': 'int', 'default': 50}, # Cloud Base
            'sabre_length': {'type': 'int', 'default': 9},   # Fast Signal
            'risk_per_trade_pct': {'type': 'float', 'default': 0.05}, 
            'atr_period': {'type': 'int', 'default': 14}, # For position sizing
            'initial_stop_atr_multiplier': {'type': 'float', 'default': 1.5}, # Fallback stop
        }

    @property
    def is_ml_strategy(self) -> bool:
        return False

    def get_feature_list(self) -> list[str]:
        return []

    def add_strategy_specific_features(self, data: pd.DataFrame) -> pd.DataFrame:
        if 'date' in data.columns:
            data.set_index('date', inplace=True, drop=False)
            
        # 1. THMA (Triple Hull) - Length 50
        thma_len = self.params['thma_length']
        hma1 = ta.hma(data['close'], length=thma_len)
        hma2 = ta.hma(hma1, length=thma_len)
        hma3 = ta.hma(hma2, length=thma_len)
        data['thma'] = (3 * hma1) - (3 * hma2) + hma3
        
        # 2. HMA - Length 50
        data['hma'] = ta.hma(data['close'], length=self.params['hma_length'])
        
        # 3. CloudMA (EMA) - Length 50
        data['cloudma'] = ta.ema(data['close'], length=self.params['cloudma_length'])
        
        # 4. Sabre (Fast HMA) - Length 9
        data['sabre'] = ta.hma(data['close'], length=self.params['sabre_length'])
        
        data.reset_index(drop=True, inplace=True)
        return data

    def get_setup_mask(self, data: pd.DataFrame) -> pd.Series:
        # Returns: 1 (Long Entry), 0 (Neutral)
        
        # Logic: 
        # Trend Condition: CloudMA > THMA AND HMA > THMA
        trend_ok = (data['cloudma'] > data['thma']) & (data['hma'] > data['thma'])
        
        # Crossovers (We need to detect the moment of crossover)
        # Using previous row values shift(1)
        sabre = data['sabre']
        cloudma = data['cloudma']
        hma = data['hma']
        
        sabre_prev = sabre.shift(1)
        cloudma_prev = cloudma.shift(1)
        hma_prev = hma.shift(1)
        
        # Entry 1: Sabre Crosses CloudMA
        # Current Sabre > CloudMA AND Prev Sabre <= Prev CloudMA
        x_cloud = (sabre > cloudma) & (sabre_prev <= cloudma_prev)
        
        # Entry 2: Sabre Crosses HMA
        # Current Sabre > HMA AND Prev Sabre <= Prev HMA
        x_hma = (sabre > hma) & (sabre_prev <= hma_prev)
        
        # Final Entry Signal
        buy_signal = trend_ok & (x_cloud | x_hma)
        
        signal = pd.Series(0, index=data.index)
        signal[buy_signal] = 1
        
        return signal
