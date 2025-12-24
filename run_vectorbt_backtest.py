import vectorbt as vbt
import pandas as pd
import pandas_ta as ta
import numpy as np
import argparse
import os

# --- Argument Parser ---
parser = argparse.ArgumentParser(description='Run VectorBT Backtest')
parser.add_argument('--ticker', type=str, default='NQ=F', help='Ticker symbol')
parser.add_argument('--interval', type=str, default='5m', help='Data interval')
parser.add_argument('--sabre_length', type=int, default=9, help='Sabre HMA Length')
parser.add_argument('--hma_length', type=int, default=50, help='Trend HMA Length')
parser.add_argument('--thma_length', type=int, default=50, help='Cloud THMA Length')
parser.add_argument('--cloudma_length', type=int, default=50, help='Cloud EMA/MA Length')
args = parser.parse_args()

# --- Load Data ---
csv_filename = f"{args.ticker}_{args.interval}.csv"
possible_paths = [
    csv_filename,
    os.path.join("AlphaSuite", csv_filename),
    os.path.join(os.path.dirname(__file__), csv_filename)
]
csv_path = next((p for p in possible_paths if os.path.exists(p)), csv_filename)

print(f"Loading data from {csv_path}...")
df = pd.read_csv(csv_path)
df['date'] = pd.to_datetime(df['date'])
df.set_index('date', inplace=True)
df.columns = [c.lower() for c in df.columns]

# --- Indicators ---
print("Calculating Indicators...")
close = df['close']

# 1. Sabre (Fast HMA)
sabre = ta.hma(close, length=args.sabre_length)

# 2. Trend HMA (Slow HMA)
hma = ta.hma(close, length=args.hma_length)

# 3. THMA (Triple Hull) - Correct Formula
# THMA = (3 * HMA1) - (3 * HMA2) + HMA3
thma_len = args.thma_length
hma1 = ta.hma(close, length=thma_len)
hma2 = ta.hma(hma1, length=thma_len)
hma3 = ta.hma(hma2, length=thma_len)
thma = (3 * hma1) - (3 * hma2) + hma3

# 4. CloudMA (EMA)
cloudma = ta.ema(close, length=args.cloudma_length)

# --- Logic Implementation ---
# Trend Condition: CloudMA > THMA and HMA > THMA
# Note: This checks strictly.
trend_ok = (cloudma > thma) & (hma > thma)

# Entry Signals (Crossovers)
# 1. Sabre Crosses CloudMA
# 2. Sabre Crosses HMA
# VectorBT `vbt.crossed_above` handles crossover logic cleanly.
x_cloud = sabre.vbt.crossed_above(cloudma)
x_hma = sabre.vbt.crossed_above(hma)

entries = trend_ok & (x_cloud | x_hma)

# Exit Signals
# Sabre Crosses DOWN HMA
exits = sabre.vbt.crossed_below(hma)

# --- Simulation ---
print(f"Entries: {entries.sum()} | Exits: {exits.sum()}")
print(f"Running VectorBT Simulation... ({len(df)} bars)")

pf = vbt.Portfolio.from_signals(
    close, 
    entries, 
    exits, 
    init_cash=100000,
    fees=0.0005, 
    slippage=0.0005 
)

# --- Stats ---
print("\n--- VectorBT Results ---")
print(f"Total Return: {pf.total_return():.2%}")
# print(f"Win Rate: {pf.win_rate():.2%}") # Deprecated/Missing
print(f"Total Trades: {pf.total_trades()}")
print(f"Max Drawdown: {pf.max_drawdown():.2%}")
print(f"Sharpe Ratio: {pf.sharpe_ratio():.2f}")

print("\n--- Detailed Stats ---")
print(pf.stats())

# Access trade records
# trades = pf.trades.records_readable
# print(trades.head())

print("\nSaved report to vbt_report.html (if we wanted)")
