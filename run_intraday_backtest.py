import pandas as pd
import pandas_ta as ta
import argparse
import os
import sys

# Import Strategies
from strategies.smc_v1 import SMCStrategyV1
from strategies.smc_v1_vwap import SMCStrategyV1VWAP
from strategies.smc_v2 import SMCStrategyV2
from strategies.smc_v3 import SMCStrategyV3
from strategies.smc_crypto_vwap import SMCCryptoStrategy
from strategies.smc_ultimate import SMCUltimateStrategy
from strategies.alphasmc import AlphaSMCStrategy
from strategies.nanobanana import NanoBananaStrategy
from strategies.hull_trend import HullTrendStrategy
from strategies.advanced_cloud import AdvancedCloudStrategy
from strategies.sabre_strategy import SabreCloudStrategy
from strategies.buyside_hmathema import BuysideHmaThemaStrategy

# Parse Arguments
parser = argparse.ArgumentParser(description='Run Intraday Backtest')
parser.add_argument('--ticker', type=str, default='SPY', help='Ticker symbol')
parser.add_argument('--interval', type=str, default='5m', help='Data interval (e.g., 5m, 1m)')
parser.add_argument('--version', type=str, default='v2', choices=['v1', 'v1_vwap', 'v2', 'v3', 'nb', 'hull', 'cloud', 'sabre', 'buyside', 'SMC_crypto_vwap', 'ultimate', 'alphasmc'], 
                    help='Strategy Version: v1, v1_vwap, v2, v3, nb, hull, cloud, sabre, buyside, SMC_crypto_vwap, ultimate, alphasmc')
parser.add_argument('--hold_overnight', action='store_true', help='If set, do not force close positions at EOD.')
parser.add_argument('--use-db', action='store_true', help='Load data from PostgreSQL database instead of CSV.')
parser.add_argument('--no-tp', action='store_true', help='Disable fixed Take Profit (Let winners run).')
parser.add_argument('--fixed-qty', type=float, default=10, help='Use fixed quantity for every trade (instead of ATR sizing).')
parser.add_argument('--min-atr', type=float, default=5.0, help='Minimum ATR required to enter a trade.')
parser.add_argument('--max-loss', type=float, default=1000, help='Daily Max Loss circuit breaker.')
parser.add_argument('--trail-atr', type=float, default=None, help='ATR Multiplier for Trailing Stop (e.g. 2.0).')
parser.add_argument('--sl-multiplier', type=float, default=1.5, help='ATR Multiplier for Initial Stop Loss.')
parser.add_argument('--vwap-mode', type=str, default='none', choices=['none', 'and', 'or'], help='VWAP Filter Mode for Ultimate Strategy.')
parser.add_argument('--vwap-std', type=float, default=1.0, help='VWAP Standard Deviation Multiplier.')
args = parser.parse_args()

# Select Strategy
if args.version == 'v1':
    StrategyClass = SMCStrategyV1
    use_limit_orders = False
    strategy_name = "V1 (Original Breakout)"
elif args.version == 'v2':
    StrategyClass = SMCStrategyV2
    use_limit_orders = True
    strategy_name = "V2 (Retest Entry)"
elif args.version == 'v3':
    StrategyClass = SMCStrategyV3
    use_limit_orders = True
    strategy_name = "V3 (Retest + HMA Filter)"
elif args.version == 'nb':
    StrategyClass = NanoBananaStrategy
    use_limit_orders = False 
    strategy_name = "NanoBanana (Dip Buy)"
elif args.version == 'hull':
    StrategyClass = HullTrendStrategy
    use_limit_orders = False
    strategy_name = "THMA Trend (Triple Hull)"
elif args.version == 'cloud':
    StrategyClass = AdvancedCloudStrategy
    use_limit_orders = False
    strategy_name = "Cloud + VWAP Bands"
elif args.version == 'sabre':
    StrategyClass = SabreCloudStrategy
    use_limit_orders = False
    strategy_name = "Sabre + Cloud MA"
elif args.version == 'v1_vwap':
    StrategyClass = SMCStrategyV1VWAP
    use_limit_orders = False
    strategy_name = "V1 VWAP (Breakout + VWAP OR)"
elif args.version == 'buyside':
    StrategyClass = BuysideHmaThemaStrategy
    use_limit_orders = False
    strategy_name = "Buyside HMA-THMA"
elif args.version == 'SMC_crypto_vwap':
    StrategyClass = SMCCryptoStrategy
    use_limit_orders = False
    strategy_name = "SMC Crypto (Breakout + VWAP OR)"
elif args.version == 'ultimate':
    StrategyClass = SMCUltimateStrategy
    use_limit_orders = False
    strategy_name = "SMC Ultimate (Unified)"
elif args.version == 'alphasmc':
    StrategyClass = AlphaSMCStrategy
    use_limit_orders = False
    strategy_name = "AlphaSMC (Supreme Institutional)"

# Load data
df = pd.DataFrame()

if args.use_db:
    print(f"Loading data from Database for {args.ticker} ({args.interval})...")
    
    # DB Setup
    from dotenv import load_dotenv
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    
    load_dotenv()
    
    # 2. Set Fallback DATABASE_URL if missing
    if not os.getenv('DATABASE_URL'):
        # User confirmed port 5433
        print("⚠️ DATABASE_URL not found in .env. Using user-specified default: postgresql://postgres:postgres@localhost:5433/alphasuite")
        os.environ['DATABASE_URL'] = "postgresql://postgres:postgres@localhost:5433/alphasuite"
        
    try:
        from core.db import SessionLocal
        from core.model import Company, IntradayPriceHistory
        
        db = SessionLocal()
        
        # Get Company
        company = db.query(Company).filter(Company.symbol == args.ticker).first()
        if not company:
            print(f"❌ Company {args.ticker} not found in database.")
            sys.exit(1)
            
        print(f"Found Company ID: {company.id}")
        
        # Get Data
        query = db.query(IntradayPriceHistory).filter(
            IntradayPriceHistory.company_id == company.id,
            IntradayPriceHistory.interval == args.interval
        ).order_by(IntradayPriceHistory.date.asc())
        
        # Use pandas read_sql for easier DF conversion (requires a statement or query object usually, 
        # but ORM objects to list of dicts is safer given simple schema)
        results = query.all()
        
        if not results:
             print(f"❌ No data found for {args.ticker} {args.interval} in database.")
             sys.exit(1)
             
        data_list = []
        for r in results:
            data_list.append({
                'date': r.date,
                'open': r.open,
                'high': r.high,
                'low': r.low,
                'close': r.close,
                'volume': r.volume
            })
            
        df = pd.DataFrame(data_list)
        print(f"✅ Loaded {len(df)} bars from database.")
        
    except Exception as e:
        print(f"❌ DB Error: {e}")
        sys.exit(1)
    finally:
        if 'db' in locals():
            db.close()

else:
    # CSV Backup
    csv_filename = f"{args.ticker}_{args.interval}.csv"
    possible_paths = [
        csv_filename,
        os.path.join("AlphaSuite", csv_filename),
        os.path.join(os.path.dirname(__file__), csv_filename)
    ]
    csv_path = next((p for p in possible_paths if os.path.exists(p)), csv_filename)
    
    print(f"Loading data from {csv_path}...")
    if not os.path.exists(csv_path):
         print(f"❌ File not found: {csv_path}")
         sys.exit(1)
         
    df = pd.read_csv(csv_path)

# Ensure 'date' column is datetime

# Ensure 'date' column is datetime
df['date'] = pd.to_datetime(df['date'])
df.columns = [c.lower() for c in df.columns]

print(f"--- Backtest Configuration ---")
print(f"Strategy: {strategy_name}")
print(f"Ticker: {args.ticker}")
print(f"Time Frame: {args.interval}")
print(f"Data Range: {df['date'].min()} to {df['date'].max()}")
print(f"Total Bars: {len(df)}")
print(f"------------------------------")

# Initialize Strategy and Load Default Parameters
strategy_instance = StrategyClass()
default_params = StrategyClass.define_parameters()
strategy_instance.params = {k: v['default'] for k, v in default_params.items()}

# Override with user-provided args if applicable (custom mapping)
strategy_instance.params.update({
    'risk_per_trade_pct': 0.05, 
    'initial_stop_atr_multiplier': args.sl_multiplier,
    'vwap_filter_mode': args.vwap_mode,
    'vwap_std_multiplier': args.vwap_std,
})

# Specialized overrides for other legacy strategies (kept for safety)
if args.version in ['nb', 'hull', 'cloud', 'sabre', 'buyside']:
    strategy_instance.params.update({
        'hma_length': 50,
        'cloud_fast': 20,
        'cloud_slow': 50,
        'sabre_length': 9,
    })

# Features
df = strategy_instance.add_strategy_specific_features(df)
df['entry_signal'] = strategy_instance.get_setup_mask(df)

if 'atr' not in df.columns:
    df['atr'] = ta.atr(df['high'], df['low'], df['close'], length=strategy_instance.params['atr_period'])

# Debug: Filter Stats
print("\n--- Filter Analysis ---")
total_bars = len(df)
smc_raw = (df['smc_signal'] == 1).sum()
print(f"Raw SMC Buy Signals: {smc_raw}")

if smc_raw > 0:
    for col in ['mtf_bullish', 'volume_surge', 'rsi_neutral', 'atr_expanding', 'good_trading_hours', 'valid_pullback']:
        if col in df.columns:
            matches = (df[col] == True).sum()
            print(f"Filter {col}: {matches} bars ({matches/total_bars*100:.2f}%)")
            
            # Intersection with SMC Signal
            overlap = ((df['smc_signal'] == 1) & (df[col] == True)).sum()
            print(f"  Overlap with SMC Signal: {overlap}")

print(f"Final Filtered Signals: {df['entry_signal'].sum()}")
print("-----------------------\n")

# --- Optimization: Loop ---
initial_capital = 100000
equity = initial_capital
trades = []
position = None 
entry_price = 0
stop_loss = 0
take_profit = 0 # New
shares = 0

# Limit Order State
limit_pending = False
limit_price = 0.0
limit_sl = 0.0

# Daily Loss Circuit Breaker
daily_max_loss = -abs(args.max_loss) # Ensure negative
daily_pnl = 0.0
current_day = None

for i, row in df.iterrows():
    # Update Day and Reset Daily PnL
    row_day = row['date'].date()
    if current_day != row_day:
        current_day = row_day
        daily_pnl = 0.0

    # 1. Manage Open Position
    if position is not None:
        # A. Long Management
        if position == 'long':
            # Stop Loss
            if row['low'] <= stop_loss:
                exit_price = stop_loss 
                pnl = (exit_price - entry_price) * shares
                equity += pnl
                daily_pnl += pnl
                trades.append({'entry_date': entry_date, 'exit_date': row['date'], 'entry_price': entry_price, 'exit_price': exit_price, 'shares': shares, 'pnl': pnl, 'return_pct': (exit_price - entry_price) / entry_price * 100, 'exit_reason': 'Stop Loss'})
                position = None
                shares = 0
                continue 
            
            # Sabre Strategy Exits
            if hasattr(args, 'version') and args.version == 'sabre':
                # TP: Touch VWAP or Upper Band
                if 'vwap_upper' in row:
                     if row['high'] >= row['vwap_upper']:
                         exit_price = row['vwap_upper']
                         pnl = (exit_price - entry_price) * shares
                         equity += pnl
                         daily_pnl += pnl
                         trades.append({'entry_date': entry_date, 'exit_date': row['date'], 'entry_price': entry_price, 'exit_price': exit_price, 'shares': shares, 'pnl': pnl, 'return_pct': (exit_price - entry_price) / entry_price * 100, 'exit_reason': 'Take Profit (VWAP Band)'})
                         position = None
                         shares = 0
                         continue
                
                # SL: Close below THMA (Cloud MA)
                if 'thma' in row and not pd.isna(row['thma']):
                    if row['close'] < row['thma']:
                         exit_price = row['close']
                         pnl = (exit_price - entry_price) * shares
                         equity += pnl
                         daily_pnl += pnl
                         trades.append({'entry_date': entry_date, 'exit_date': row['date'], 'entry_price': entry_price, 'exit_price': exit_price, 'shares': shares, 'pnl': pnl, 'return_pct': (exit_price - entry_price) / entry_price * 100, 'exit_reason': 'Stop Loss (Cloud MA)'})
                         position = None
                         shares = 0
                         continue

                         continue

            # Buyside HMA-THMA Exits
            if hasattr(args, 'version') and args.version == 'buyside':
                # SL: Sabre crosses down HMA
                if 'sabre' in row and 'hma' in row:
                    if row['sabre'] < row['hma']:
                         exit_price = row['close']
                         pnl = (exit_price - entry_price) * shares
                         equity += pnl
                         daily_pnl += pnl
                         trades.append({'entry_date': entry_date, 'exit_date': row['date'], 'entry_price': entry_price, 'exit_price': exit_price, 'shares': shares, 'pnl': pnl, 'return_pct': (exit_price - entry_price) / entry_price * 100, 'exit_reason': 'Stop Loss (Sabre < HMA)'})
                         position = None
                         shares = 0
                         continue

            # Take Profit (2R) - Only if not sabre/buyside (and TP is set)
            if args.version != 'buyside' and take_profit is not None:
                if row['high'] >= take_profit:
                     exit_price = take_profit
                     pnl = (exit_price - entry_price) * shares
                     equity += pnl
                     daily_pnl += pnl
                     trades.append({'entry_date': entry_date, 'exit_date': row['date'], 'entry_price': entry_price, 'exit_price': exit_price, 'shares': shares, 'pnl': pnl, 'return_pct': (exit_price - entry_price) / entry_price * 100, 'exit_reason': 'Take Profit'})
                     position = None
                     shares = 0
                     continue
                 
            # TREND EXIT (User Request: Sell below HMA)
            # Only if HMA column exists (e.g. Hull/NanoBanana strategy)
            if 'hma' in row and not pd.isna(row['hma']):
                if row['close'] < row['hma']:
                     exit_price = row['close']
                     pnl = (exit_price - entry_price) * shares
                     equity += pnl
                     daily_pnl += pnl
                     trades.append({'entry_date': entry_date, 'exit_date': row['date'], 'entry_price': entry_price, 'exit_price': exit_price, 'shares': shares, 'pnl': pnl, 'return_pct': (exit_price - entry_price) / entry_price * 100, 'exit_reason': 'Trend Change (HMA)'})
                     position = None
                     shares = 0
                     continue

        # B. Short Management
        elif position == 'short':
            # Stop Loss (Price > SL)
            if row['high'] >= stop_loss:
                exit_price = stop_loss
                pnl = (entry_price - exit_price) * shares
                equity += pnl
                daily_pnl += pnl
                trades.append({'entry_date': entry_date, 'exit_date': row['date'], 'entry_price': entry_price, 'exit_price': exit_price, 'shares': shares, 'pnl': pnl, 'return_pct': (entry_price - exit_price) / entry_price * 100, 'exit_reason': 'Stop Loss'})
                position = None
                shares = 0
                continue
            
            # Take Profit (Low <= TP)
            if take_profit is not None and row['low'] <= take_profit:
                 exit_price = take_profit
                 pnl = (entry_price - exit_price) * shares
                 equity += pnl
                 daily_pnl += pnl
                 trades.append({'entry_date': entry_date, 'exit_date': row['date'], 'entry_price': entry_price, 'exit_price': exit_price, 'shares': shares, 'pnl': pnl, 'return_pct': (entry_price - exit_price) / entry_price * 100, 'exit_reason': 'Take Profit'})
                 position = None
                 shares = 0
                 continue
                 
            # TREND EXIT (Buy above HMA)
            if 'hma' in row and not pd.isna(row['hma']):
                if row['close'] > row['hma']:
                     exit_price = row['close']
                     pnl = (entry_price - exit_price) * shares
                     equity += pnl
                     daily_pnl += pnl
                     trades.append({'entry_date': entry_date, 'exit_date': row['date'], 'entry_price': entry_price, 'exit_price': exit_price, 'shares': shares, 'pnl': pnl, 'return_pct': (entry_price - exit_price) / entry_price * 100, 'exit_reason': 'Trend Change (HMA)'})
                     position = None
                     shares = 0
                     continue
                 
        # EOD Exit (Both)
        if not args.hold_overnight:
            if row['date'].hour == 15 and row['date'].minute >= 55:
                 exit_price = row['close']
                 if position == 'long':
                     pnl = (exit_price - entry_price) * shares
                 else:
                     pnl = (entry_price - exit_price) * shares
                 equity += pnl
                 daily_pnl += pnl
                 trades.append({'entry_date': entry_date, 'exit_date': row['date'], 'entry_price': entry_price, 'exit_price': exit_price, 'shares': shares, 'pnl': pnl, 'return_pct': 0.0, 'exit_reason': 'EOD Close'})
                 position = None
                 shares = 0
                 continue

    # 2. Entry Logic
    if position is None:
        # Daily Loss Circuit Breaker
        if daily_pnl <= daily_max_loss:
            continue
            
        # Session Filter (Disabled for debugging or if using strategy filter)
        # if row['date'].hour > 15 or (row['date'].hour == 15 and row['date'].minute > 30):
        #      continue
             
        # Check Signal
        signal = row['entry_signal']
        
        if signal == 1: # LONG
            atr_val = row['atr']
            # Volatility Filter
            if atr_val < args.min_atr:
                print(f"DEBUG: Signal at {row['date']} rejected (ATR {atr_val:.2f} < {args.min_atr})")
                continue

            # Fixed Quantity logic
            entry_price = row['close']
            sl_dist = strategy_instance.params['initial_stop_atr_multiplier'] * atr_val
            stop_loss = entry_price - sl_dist
            take_profit = None if args.no_tp else (entry_price + (sl_dist * 2.0))
            shares = args.fixed_qty
            
            if shares > 0:
                position = 'long'
                entry_date = row['date']
                print(f"DEBUG: LONG Entry at {entry_date} (Price {entry_price:.2f}, SL {stop_loss:.2f})")
                    
        elif signal == -1: # SHORT
            atr_val = row['atr']
            # Volatility Filter
            if atr_val < args.min_atr:
                continue

            # Fixed Quantity logic
            entry_price = row['close']
            sl_dist = strategy_instance.params['initial_stop_atr_multiplier'] * atr_val
            stop_loss = entry_price + sl_dist
            take_profit = None if args.no_tp else (entry_price - (sl_dist * 2.0))
            shares = args.fixed_qty
            
            if shares > 0:
                position = 'short'
                entry_date = row['date']
                        
    # 3. manage Take Profit & EOD Exit (Day Trade)
    if position == 'long':
        # Check Take Profit
        if take_profit is not None and row['high'] >= take_profit:
             exit_price = take_profit
             pnl = (exit_price - entry_price) * shares
             equity += pnl
             trades.append({
                'entry_date': entry_date,
                'exit_date': row['date'],
                'entry_price': entry_price,
                'exit_price': exit_price,
                'shares': shares,
                'pnl': pnl,
                'return_pct': (exit_price - entry_price) / entry_price * 100,
                'exit_reason': 'Take Profit (2R)'
            })
             position = None
             shares = 0
             continue

        # Check EOD Exit (15:55)
        # Assuming NY Time logic in data or approximate
        if not args.hold_overnight and row['date'].hour == 15 and row['date'].minute >= 55:
             exit_price = row['close']
             pnl = (exit_price - entry_price) * shares
             equity += pnl
             trades.append({
                'entry_date': entry_date,
                'exit_date': row['date'],
                'entry_price': entry_price,
                'exit_price': exit_price,
                'shares': shares,
                'pnl': pnl,
                'return_pct': (exit_price - entry_price) / entry_price * 100,
                'exit_reason': 'EOD Close'
            })
             position = None
             shares = 0
             continue


# Finalize open position
if position == 'long':
    row = df.iloc[-1]
    exit_price = row['close']
    pnl = (exit_price - entry_price) * shares
    equity += pnl
    trades.append({
        'entry_date': entry_date,
        'exit_date': row['date'],
        'entry_price': entry_price,
        'exit_price': exit_price,
        'shares': shares,
        'pnl': pnl,
        'return_pct': (exit_price - entry_price) / entry_price * 100,
        'exit_reason': 'Open at End'
    })

# --- Results ---
trades_df = pd.DataFrame(trades)

print(f"\n--- Strategy Performance Report ---")
total_net_profit = equity - initial_capital
print(f"Total Net Profit: ${total_net_profit:,.2f}")
print(f"Total Return: {(total_net_profit)/initial_capital*100:.2f}%")
print(f"Final Equity: ${equity:,.2f}")

if not trades_df.empty:
    print(f"Total Trades: {len(trades_df)}")
    
    gross_profit = trades_df[trades_df['pnl'] > 0]['pnl'].sum()
    gross_loss = abs(trades_df[trades_df['pnl'] < 0]['pnl'].sum())
    
    win_trades = trades_df[trades_df['pnl'] > 0]
    loss_trades = trades_df[trades_df['pnl'] <= 0]
    
    win_rate = (len(win_trades) / len(trades_df)) * 100
    print(f"Win Rate: {win_rate:.2f}% ({len(win_trades)}W / {len(loss_trades)}L)")
    
    profit_factor = gross_profit / gross_loss if gross_loss != 0 else float('inf')
    print(f"Profit Factor: {profit_factor:.2f}")
    
    # Max Drawdown
    trades_df = trades_df.sort_values('exit_date')
    current_eq = initial_capital
    drawdowns = []
    running_peak = initial_capital
    
    for pnl in trades_df['pnl']:
        current_eq += pnl
        if current_eq > running_peak:
            running_peak = current_eq
        dd = (current_eq - running_peak) / running_peak * 100
        drawdowns.append(dd)
        
    max_dd = min(drawdowns) if drawdowns else 0.0
    print(f"Max Drawdown: {max_dd:.2f}%")

    # --- Daily Profit Analysis ---
    print(f"\n--- Daily Profit Analysis (ATR 1.5x) ---")
    trades_df['day'] = trades_df['exit_date'].dt.date
    daily_stats = trades_df.groupby('day').agg({
        'pnl': 'sum',
        'shares': 'count' # Count of trades per day
    }).rename(columns={'shares': 'trades'})
    
    print(daily_stats)
    print(f"Best Day: ${daily_stats['pnl'].max():,.2f}")
    print(f"Worst Day: ${daily_stats['pnl'].min():,.2f}")
    print(f"Win Days: {len(daily_stats[daily_stats['pnl'] > 0])} / {len(daily_stats)}")

    # output
    output_file = f"trades_{args.ticker}_{args.interval}.csv"
    trades_df.to_csv(output_file, index=False)
    print(f"\nTrades saved to {output_file}")
else:
    print("No trades executed.")
