import pandas as pd
import matplotlib.pyplot as plt
import argparse

parser = argparse.ArgumentParser(description='Plot Intraday Trades')
parser.add_argument('--ticker', type=str, default='NQ=F', help='Ticker symbol')
parser.add_argument('--interval', type=str, default='1m', help='Data interval')
args = parser.parse_args()

# Load Data and Trades
import os

# Load Data and Trades
import os
data_filename = f"{args.ticker}_{args.interval}.csv"
# Check both current dir and AlphaSuite dir
if os.path.exists(data_filename):
    data_file = data_filename
elif os.path.exists(os.path.join("AlphaSuite", data_filename)):
    data_file = os.path.join("AlphaSuite", data_filename)
else:
    # Default to filename and let pandas fail/error if not found
    data_file = data_filename

trades_file = f"trades_{args.ticker}_{args.interval}.csv"

print(f"Loading data from {data_file}...")
df = pd.read_csv(data_file)
df['date'] = pd.to_datetime(df['date'])
df.set_index('date', inplace=True)

print(f"Loading trades from {trades_file}...")
trades = pd.read_csv(trades_file)
trades['entry_date'] = pd.to_datetime(trades['entry_date'])
trades['exit_date'] = pd.to_datetime(trades['exit_date'])

# Plot
plt.figure(figsize=(15, 8))
plt.plot(df.index, df['close'], label='Close Price', color='black', alpha=0.6, linewidth=1)

# Plot Trades
for i, trade in trades.iterrows():
    # Entry
    plt.scatter(trade['entry_date'], trade['entry_price'], color='green', marker='^', s=100, label='Entry' if i==0 else "")
    # Exit
    plt.scatter(trade['exit_date'], trade['exit_price'], color='red', marker='v', s=100, label='Exit' if i==0 else "")
    # Line
    plt.plot([trade['entry_date'], trade['exit_date']], [trade['entry_price'], trade['exit_price']], color='blue', linestyle='--', alpha=0.5)

plt.title(f"{args.ticker} ({args.interval}) Trade Execution")
plt.legend()
plt.grid(True, which='both', linestyle='--', linewidth=0.5)
plt.tight_layout()

output_img = f"{args.ticker}_{args.interval}_chart.png"
plt.savefig(output_img)
print(f"Chart saved to {output_img}")
