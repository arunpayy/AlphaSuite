
import pandas as pd
import pandas_ta as ta
from pybroker_trainer.strategy_sdk import BaseStrategy

class SabreCloudStrategy(BaseStrategy):
    @staticmethod
    def define_parameters():
        return {
            'hma_length': {'type': 'int', 'default': 50},
            'sabre_length': {'type': 'int', 'default': 0}, # 0 = Sabre is HMA. >0 = Separate Sabre MA.
            'vwap_anchor': {'type': 'str', 'default': 'D'},
            'vwap_std': {'type': 'float', 'default': 1.0},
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
        if 'date' in data.columns:
            data.set_index('date', inplace=True, drop=False)
            
        # 1. HMA (Trend Fast)
        hma_len = self.params['hma_length']
        data['hma'] = ta.hma(data['close'], length=hma_len)
        
        # 2. THMA (Cloud MA / Trend Slow)
        # THMA = 3*HMA1 - 3*HMA2 + HMA3 (using same length to create the 'lagged' counterpart?)
        # Usually THMA uses same length but is effectively faster than SMA.
        # But here we want HMA to cross THMA.
        # Let's calculate THMA(50).
        
        hma1 = data['hma']
        hma2 = ta.hma(hma1, length=hma_len)
        hma3 = ta.hma(hma2, length=hma_len)
        data['thma'] = (3 * hma1) - (3 * hma2) + hma3
        
        # 3. Sabre (Signal Line)
        # If sabre_length is 0, Sabre = HMA.
        if self.params['sabre_length'] > 0:
            data['sabre'] = ta.hma(data['close'], length=self.params['sabre_length'])
        else:
            data['sabre'] = data['hma']
            
        # 4. VWAP + Upper Band (Target)
        data['vwap'] = ta.vwap(data['high'], data['low'], data['close'], data['volume'], anchor=self.params['vwap_anchor'])
        # Rolling Std for Bands
        rolling_std = data['close'].rolling(window=50).std()
        data['vwap_upper'] = data['vwap'] + (rolling_std * self.params['vwap_std'])
        data['vwap_lower'] = data['vwap'] - (rolling_std * self.params['vwap_std'])
        
        data.reset_index(drop=True, inplace=True)
        return data

    def get_setup_mask(self, data: pd.DataFrame) -> pd.Series:
        # Returns: 1 (Long), 0 (Neutral)
        
        # Trend Up: HMA > THMA
        trend_up = (data['hma'] > data['thma'])
        
        # Buy Trigger: Sabre Crosses CloudMA (THMA)
        # Since Sabre=HMA by default, this is exactly the trend change.
        # If Sabre is faster, it might cross earlier.
        
        # We simply want to be LONG if Trend is Up AND Price > THMA (implied stop condition)
        # Backtest runner handles the "entry" event. Here we signal the STATE.
        
        long_condition = trend_up & (data['close'] > data['thma'])
        
        signal = pd.Series(0, index=data.index)
        signal[long_condition] = 1
        
        return signal
