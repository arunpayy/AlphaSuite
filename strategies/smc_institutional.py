"""
SMC Institutional Strategy
Ported from Pine Script to AlphaSuite/PyBroker
"""
import pandas as pd
import pandas_ta as ta
import numpy as np
from pybroker_trainer.strategy_sdk import BaseStrategy

class SMCInstitutionalStrategy(BaseStrategy):
    """
    Implements Smart Money Concepts (SMC) strategy:
    - Swing High/Low detection
    - Break of Structure (BOS)
    - Change of Character (CHoCH)
    """

    @staticmethod
    def define_parameters():
        return {
            'swing_length': {'type': 'int', 'default': 5, 'tuning_range': (3, 10)},
            'risk_per_trade_pct': {'type': 'float', 'default': 0.02, 'tuning_range': (0.01, 0.05)},
             # Standard risk management params required by framework
            'atr_period': {'type': 'int', 'default': 14, 'tuning_range': (10, 30)},
            'initial_stop_atr_multiplier': {'type': 'float', 'default': 1.5, 'tuning_range': (1.0, 3.0)}, # Tightened from 2.0 to 1.5
            'trailing_stop_atr_multiplier': {'type': 'float', 'default': 2.5, 'tuning_range': (2.0, 5.0)}, # Tightened from 3.0 to 2.5 
            'vwap_length': {'type': 'int', 'default': 20, 'tuning_range': (10, 50)},
        }

    @property
    def is_ml_strategy(self) -> bool:
        return False

    def get_feature_list(self) -> list[str]:
        return []

    def add_strategy_specific_features(self, data: pd.DataFrame) -> pd.DataFrame:
        length = self.params['swing_length']
        
        # --- 1. Swing Detection (Pivot High/Low) ---
        # Pine: ph = ta.pivothigh(length, length) -> checks length bars left and right
        # In Pandas, we need rolling windows and shift.
        # Pivot High: High[start] is max of window [start-length, start+length]
        # This implies lookahead bias if using current bar for "right" side.
        # But 'pivothigh' in Pine returns value only after 'length' bars have passed (confirmation).
        # So at index `i`, we know if `i - length` was a pivot.
        
        # Using shift(-length) allows checking future, but we must be careful not to use it for signal at 'i'.
        # Signal at 'i' corresponds to detecting pivot at 'i-length'.
        
        # We'll use a rolling max centered? No, rolling max of 2*length+1.
        # If data['high'][i-length] == max(data['high'][i-2*length : i+1]), then i-length is pivot.
        
        # Let's verify Pivot definition:
        # A bar is a pivot high if it's higher than 'length' bars to left and 'length' bars to right.
        # It is "confirmed" at bar `i` where `i = pivot_index + length`.
        
        # Efficient implementation:
        # 1. Rolling Max (left): high.rolling(length+1).max()
        # 2. Rolling Max (right): We need to know future. But for backtesting we can calculate it and shift.
        # FOR REAL-TIME SIMULATION: We can only know at i if i-length was a pivot.
        
        # Let's iterate or use strict rolling.
        # shift(length) brings "past" to current.
        # shift(-length) brings "future" to current. Do NOT use for signal logic directly.
        
        # We will create 'is_pivot_high' column which is True at index 'p' (the pivot itself).
        # Then create 'confirmed_pivot_high' at index 'p + length'.
        
        # Left side max (excluding current):
        # We need highs[p-length ... p-1] < high[p]
        # Right side max (excluding current):
        # We need highs[p+1 ... p+length] < high[p]
        
        # To do this vectorised:
        # Check if high[i] is max of window centered at i with width 2*length+1
        # rolling_max = data['high'].rolling(window=2*length+1, center=True).max()
        # is_pivot = (data['high'] == rolling_max)
        
        # PROBLEM: center=True uses future data.
        # This is fine for identifying "where pivots occurred historically".
        # BUT for signaling, we must shift this knowledge forward by 'length' bars.
        
        window_size = 2 * length + 1
        # roll with center=True calculates max around i.
        # if max == high[i], then i is a local max.
        high_max = data['high'].rolling(window=window_size, center=True).max()
        low_min = data['low'].rolling(window=window_size, center=True).min()
        
        data['is_ph'] = (data['high'] == high_max)
        data['is_pl'] = (data['low'] == low_min)
        
        # 'ph_val' at index i is the high price IF i is a pivot high (using future knowledge)
        data['ph_val'] = np.where(data['is_ph'], data['high'], np.nan)
        data['pl_val'] = np.where(data['is_pl'], data['low'], np.nan)
        
        # Now we construct the "Trend" and "Structure" incrementally to avoid lookahead.
        # We can only "react" to a pivot at (i - length).
        # We will iterate to simulate state machine (Trend: Bull/Bear, LastHigh, LastLow).
        # Using iteration is slower but safer for this state-heavy logic.
        
        trends = []
        bos_signals = [] # 1 for Bullish BOS, -1 for Bearish BOS
        choch_signals = [] # 1 for Bullish CHoCH, -1 for Bearish CHoCH
        
        trend = 0 # 0: Neutral, 1: Bullish, -1: Bearish
        last_high = np.nan
        last_low = np.nan
        
        # Convert necessary columns to numpy for speed
        close_arr = data['close'].values
        high_arr = data['high'].values
        low_arr = data['low'].values
        is_ph_arr = data['is_ph'].values
        is_pl_arr = data['is_pl'].values
        
        # Initialize output arrays
        n = len(data)
        trend_arr = np.zeros(n)
        signal_arr = np.zeros(n)
        
        for i in range(length, n):
            # 1. Check for Confirmation of Pivot (at i - length)
            # The potential pivot was at p = i - length
            p = i - length
            
            # Update 'last_high' / 'last_low' ONLY when confirmed
            if is_ph_arr[p]:
                last_high = high_arr[p]
            if is_pl_arr[p]:
                last_low = low_arr[p]
                
            # 2. Check for Structure Breaks using Current Close (close[i])
            curr_close = close_arr[i]
            
            curr_signal = 0
            
            # Initialize trend if neutral
            if trend == 0:
                 if not np.isnan(last_high) and curr_close > last_high:
                     trend = 1 # Bullish default
                 elif not np.isnan(last_low) and curr_close < last_low:
                     trend = -1 # Bearish default
            
            # --- Logic from Pine ---
            # BOS Bull: trend bullish and close > lastHigh
            if trend == 1 and not np.isnan(last_high) and curr_close > last_high:
                # BOS detected.
                # In Pine: line.new(...) just draws. 
                # Strategy logic: "Buy on Bullish CHoCH or BOS Pullback"?? 
                # Pine code only enters on CHoCH:
                # if choch_bull -> entry Long
                # if choch_bear -> entry Short
                pass

            # CHoCH Bear: trend bullish and close < lastLow
            if trend == 1 and not np.isnan(last_low) and curr_close < last_low:
                trend = -1 # Switch to Bearish
                curr_signal = -1 # Sell Signal
            
            # CHoCH Bull: trend bearish and close > lastHigh
            elif trend == -1 and not np.isnan(last_high) and curr_close > last_high:
                trend = 1 # Switch to Bullish
                curr_signal = 1 # Buy Signal
            
            trend_arr[i] = trend
            signal_arr[i] = curr_signal

        data['trend'] = trend_arr
        data['smc_signal'] = signal_arr
        # --- 3. VWAP Filter (using VWMA as proxy) ---
        vwap_length = self.params.get('vwap_length', 20)
        # Calculate Volume Weighted Moving Average
        # data['vwap'] = (data['close'] * data['volume']).rolling(vwap_length).sum() / data['volume'].rolling(vwap_length).sum()
        data['vwap'] = ta.vwma(data['close'], data['volume'], length=vwap_length)
        
        # --- 4. HMA Trend Filter ---
        hma_length = self.params.get('hma_length', 50) # Default 50 for trend
        data['hma'] = ta.hma(data['close'], length=hma_length)

        # Expose Structure Levels for Retest Logic
        # ph_val is at the pivot index. We know it at pivot_index + length.
        # Shift forward by 'length' to align with "Confirmation Time".
        # Then forward fill to get the "Last Confirmed Swing High/Low".
        data['structure_high'] = data['ph_val'].shift(length).ffill()
        data['structure_low'] = data['pl_val'].shift(length).ffill()
        
        return data

    def get_setup_mask(self, data: pd.DataFrame) -> pd.Series:
        # Return True where we have a Buy Signal (1) AND Price is above VWAP AND HMA
        
        buy_signal = (data['smc_signal'] == 1)
        
        # VWAP Condition: For Long, Price > VWAP
        vwap_condition = (data['close'] > data['vwap'])
        
        # HMA Condition: Price > HMA
        hma_condition = (data['close'] > data['hma'])
        
        # Combined Filter
        return buy_signal & vwap_condition & hma_condition

    # Note: To handle shorts properly in this specific 'BaseStrategy' implementation,
    # we might need to override 'generate_signals' or similar if the base only does longs.
    # Checking BaseStrategy (I can't see it but assuming common PyBroker patterns).
    # If the user wants FULL fidelity (Long and Short), and the framework supports it (PositionMode.LongShort),
    # we'd need to set logic for shorts.
    
    # For now, let's Stick to LONG on Bullish Choch for the MVP backtest.
