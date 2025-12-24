"""
SMC 1-Minute Optimized Strategy
Designed specifically for 1-minute NQ/BTC trading with enhanced filters to reduce false breakouts.

Key Improvements:
1. Multi-timeframe trend confirmation (using higher timeframe moving averages)
2. Volume surge confirmation on breakouts
3. RSI momentum filter to avoid overbought/oversold entries
4. ATR volatility expansion filter
5. Time-of-day filter (avoid low liquidity hours)
6. Quick profit-taking on short-term trades
7. Pullback entry logic for better risk/reward
"""
import pandas as pd
import pandas_ta as ta
import numpy as np
from pybroker_trainer.strategy_sdk import BaseStrategy


class AlphaSMCStrategy(BaseStrategy):
    @staticmethod
    def define_parameters():
        return {
            # Core SMC Parameters
            'swing_length': {'type': 'int', 'default': 5, 'tuning_range': (3, 10)},
            'risk_per_trade_pct': {'type': 'float', 'default': 0.02, 'tuning_range': (0.01, 0.05)},
            'atr_period': {'type': 'int', 'default': 14, 'tuning_range': (10, 30)},
            'initial_stop_atr_multiplier': {'type': 'float', 'default': 1.5, 'tuning_range': (1.0, 3.0)},
            
            # Multi-Timeframe Filters
            'mtf_fast_ma': {'type': 'int', 'default': 20, 'tuning_range': (10, 50)},
            'mtf_slow_ma': {'type': 'int', 'default': 50, 'tuning_range': (30, 100)},
            'mtf_trend_ma': {'type': 'int', 'default': 200, 'tuning_range': (100, 300)},
            
            # Volume Confirmation
            'volume_ma_period': {'type': 'int', 'default': 20, 'tuning_range': (10, 50)},
            'volume_surge_multiplier': {'type': 'float', 'default': 1.0, 'tuning_range': (0.8, 2.0)},
            
            # Momentum Filter
            'rsi_period': {'type': 'int', 'default': 14, 'tuning_range': (7, 21)},
            'rsi_overbought': {'type': 'float', 'default': 70, 'tuning_range': (65, 80)},
            'rsi_oversold': {'type': 'float', 'default': 30, 'tuning_range': (20, 35)},
            
            # ATR Volatility Filter
            'atr_expansion_threshold': {'type': 'float', 'default': 1.05, 'tuning_range': (0.9, 1.5)},
            
            # Time-of-Day Filter (1 = enabled, 0 = disabled)
            'enable_time_filter': {'type': 'int', 'default': 1, 'choices': [0, 1]},
            'market_open_buffer_minutes': {'type': 'int', 'default': 30, 'tuning_range': (15, 60)},
            'market_close_buffer_minutes': {'type': 'int', 'default': 30, 'tuning_range': (15, 60)},
            
            # Entry Refinement
            'require_pullback': {'type': 'int', 'default': 0, 'choices': [0, 1]},
            'pullback_threshold_pct': {'type': 'float', 'default': 0.15, 'tuning_range': (0.1, 0.5)},
        }

    @property
    def is_ml_strategy(self) -> bool:
        return False

    def get_feature_list(self) -> list[str]:
        return []

    def add_strategy_specific_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add all technical indicators and filters"""
        
        # ==========================================
        # 1. CORE SMC BREAKOUT LOGIC (from v1)
        # ==========================================
        length = self.params['swing_length']
        window_size = 2 * length + 1
        high_max = data['high'].rolling(window=window_size, center=True).max()
        low_min = data['low'].rolling(window=window_size, center=True).min()

        data['is_ph'] = (data['high'] == high_max)
        data['is_pl'] = (data['low'] == low_min)

        # Calculate SMC trend and signals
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

        # ==========================================
        # 2. MULTI-TIMEFRAME TREND CONFIRMATION
        # ==========================================
        data['ema_fast'] = ta.ema(data['close'], length=self.params['mtf_fast_ma'])
        data['ema_slow'] = ta.ema(data['close'], length=self.params['mtf_slow_ma'])
        data['ema_trend'] = ta.ema(data['close'], length=self.params['mtf_trend_ma'])
        
        # Trend alignment: price above all EMAs for uptrend
        data['mtf_bullish'] = (
            (data['close'] > data['ema_fast']) & 
            (data['ema_fast'] > data['ema_slow']) & 
            (data['close'] > data['ema_trend'])
        )
        data['mtf_bearish'] = (
            (data['close'] < data['ema_fast']) & 
            (data['ema_fast'] < data['ema_slow']) & 
            (data['close'] < data['ema_trend'])
        )

        # ==========================================
        # 3. VOLUME CONFIRMATION
        # ==========================================
        data['volume_ma'] = data['volume'].rolling(window=self.params['volume_ma_period']).mean()
        volume_surge_threshold = data['volume_ma'] * self.params['volume_surge_multiplier']
        data['volume_surge'] = data['volume'] > volume_surge_threshold

        # ==========================================
        # 4. RSI MOMENTUM FILTER
        # ==========================================
        data['rsi'] = ta.rsi(data['close'], length=self.params['rsi_period'])
        data['rsi_neutral'] = (
            (data['rsi'] > self.params['rsi_oversold']) & 
            (data['rsi'] < self.params['rsi_overbought'])
        )

        # ==========================================
        # 5. ATR VOLATILITY EXPANSION
        # ==========================================
        atr_period = self.params['atr_period']
        data['atr'] = ta.atr(data['high'], data['low'], data['close'], length=atr_period)
        data['atr_ma'] = data['atr'].rolling(window=atr_period).mean()
        data['atr_expanding'] = data['atr'] > (data['atr_ma'] * self.params['atr_expansion_threshold'])

        # ==========================================
        # 6. TIME-OF-DAY FILTER (For US Market Hours)
        # ==========================================
        if self.params['enable_time_filter'] == 1:
            # Ensure 'date' column is datetime
            dates = pd.to_datetime(data['date'])
            data['hour'] = dates.dt.hour
            data['minute'] = dates.dt.minute
            data['time_minutes'] = data['hour'] * 60 + data['minute']
            
            # US Market Hours: 9:30 AM - 4:00 PM ET (570 - 960 minutes)
            # Correct for UTC data: 9:30 AM ET = 14:30 UTC
            market_open = 14 * 60 + 30 + self.params['market_open_buffer_minutes'] 
            market_close = 21 * 60 - self.params['market_close_buffer_minutes'] 
            
            # Simplified for 1m NQ: Focus on High Volatility Hours
            data['good_trading_hours'] = (data['time_minutes'] >= market_open) & (data['time_minutes'] <= market_close)
        else:
            data['good_trading_hours'] = True

        # ==========================================
        # 7. PULLBACK ENTRY LOGIC
        # ==========================================
        if self.params['require_pullback'] == 1:
            # Track if we had a breakout signal in recent bars
            data['recent_breakout'] = data['smc_signal'].rolling(window=10).apply(
                lambda x: 1 if (x == 1).any() else 0, raw=True
            )
            
            # Calculate percentage from recent high (for pullback detection)
            data['recent_high'] = data['high'].rolling(window=10).max()
            data['pullback_pct'] = ((data['recent_high'] - data['close']) / data['recent_high']) * 100
            
            # Valid pullback: price pulled back by threshold but not too much
            data['valid_pullback'] = (
                (data['recent_breakout'] == 1) &
                (data['pullback_pct'] >= self.params['pullback_threshold_pct']) &
                (data['pullback_pct'] <= self.params['pullback_threshold_pct'] * 3) &
                (data['close'] > data['ema_fast'])  # Still above fast EMA
            )
        else:
            data['valid_pullback'] = True  # Disable pullback requirement

        return data

    def get_setup_mask(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate buy signals with comprehensive filtering
        Returns: Series with 1 for buy signals, 0 for no signal
        """
        
        # Start with core SMC breakout signals
        base_signal = (data['smc_signal'] == 1)
        
        # Apply all filters progressively
        filtered_signal = (
            base_signal &
            data['mtf_bullish'] &                    # Multi-timeframe trend alignment
            data['volume_surge'] &                   # Volume confirmation
            data['rsi_neutral'] &                    # RSI not overbought
            data['atr_expanding'] &                  # Volatility expansion
            data['good_trading_hours'] &             # Time-of-day filter
            (data['valid_pullback'] | ~self.params['require_pullback'])  # Pullback logic (if enabled)
        )
        
        return filtered_signal.astype(int)

    def get_additional_notes(self) -> str:
        """Return strategy description for reporting"""
        return f"""
SMC 1-Minute Optimized Strategy
--------------------------------
Enhanced filtering for 1-minute timeframe trading:
- Multi-timeframe trend alignment (EMA {self.params['mtf_fast_ma']}/{self.params['mtf_slow_ma']}/{self.params['mtf_trend_ma']})
- Volume surge confirmation ({self.params['volume_surge_multiplier']}x average)
- RSI momentum filter (neutral zone: {self.params['rsi_oversold']}-{self.params['rsi_overbought']})
- ATR volatility expansion ({self.params['atr_expansion_threshold']}x threshold)
- Time-of-day filter: {'Enabled' if self.params['enable_time_filter'] else 'Disabled'}
- Pullback entry: {'Enabled' if self.params['require_pullback'] else 'Disabled'}
- Stop loss: {self.params['initial_stop_atr_multiplier']}x ATR
"""