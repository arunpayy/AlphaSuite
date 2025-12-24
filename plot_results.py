import pandas as pd
import matplotlib.pyplot as plt
import os
import sys

# Set style
plt.style.use('ggplot')

def plot_performance(csv_path):
    if not os.path.exists(csv_path):
        print(f"File not found: {csv_path}")
        return

    print(f"Generating plots for {csv_path}...")
    df = pd.read_csv(csv_path)
    df['exit_date'] = pd.to_datetime(df['exit_date'])
    df = df.sort_values('exit_date')

    # 1. Equity Curve
    df['cumulative_pnl'] = df['pnl'].cumsum()
    # Add starting capital (optional visual)
    initial_capital = 100000
    df['equity'] = initial_capital + df['cumulative_pnl']

    plt.figure(figsize=(10, 6))
    plt.plot(df['exit_date'], df['equity'], label='Account Equity', color='blue', linewidth=2)
    plt.title('Strategy Equity Curve (Safe Mode)')
    plt.xlabel('Date')
    plt.ylabel('Equity ($)')
    plt.legend()
    plt.grid(True)
    plt.savefig('safe_mode_equity_curve.png')
    print("Saved: safe_mode_equity_curve.png")

    # 2. Daily PnL Bar Chart
    df['day'] = df['exit_date'].dt.date
    daily_pnl = df.groupby('day')['pnl'].sum()
    
    plt.figure(figsize=(10, 6))
    colors = ['green' if x > 0 else 'red' for x in daily_pnl]
    daily_pnl.plot(kind='bar', color=colors)
    plt.title('Daily Profit/Loss')
    plt.xlabel('Date')
    plt.ylabel('PnL ($)')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('safe_mode_daily_pnl.png')
    print("Saved: safe_mode_daily_pnl.png")

    # 3. Drawdown Chart
    running_peak = df['equity'].cummax()
    drawdown = (df['equity'] - running_peak) / running_peak * 100
    
    plt.figure(figsize=(10, 6))
    plt.fill_between(df['exit_date'], drawdown, 0, color='red', alpha=0.3)
    plt.plot(df['exit_date'], drawdown, color='red', linewidth=1)
    plt.title('Drawdown (%)')
    plt.xlabel('Date')
    plt.ylabel('Drawdown %')
    plt.grid(True)
    plt.savefig('safe_mode_drawdown.png')
    print("Saved: safe_mode_drawdown.png")

if __name__ == "__main__":
    # Look for the latest trades file
    target_csv = "trades_NQ=F_5m.csv"
    possible_paths = [
        target_csv,
        os.path.join("AlphaSuite", target_csv),
        os.path.join("playground", "crimson-nebula", target_csv)
    ]
    path = next((p for p in possible_paths if os.path.exists(p)), target_csv)
    
    plot_performance(path)
