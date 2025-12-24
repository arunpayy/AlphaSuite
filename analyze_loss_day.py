import pandas as pd
from sqlalchemy import create_engine
import os
import sys
from dotenv import load_dotenv

# Add current directory to path
sys.path.append(os.getcwd())

def analyze_day():
    load_dotenv()
    # Use fallback if not set
    db_url = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5433/alphasuite")
    print(f"Connecting to {db_url}...")
    
    try:
        engine = create_engine(db_url)
        
        # Query Dec 23 Data
        query = """
        SELECT date, open, high, low, close 
        FROM price_history_intraday 
        WHERE interval='1m' 
        AND date >= '2025-12-23 00:00:00' 
        AND date < '2025-12-24 00:00:00'
        ORDER BY date ASC
        """
        df = pd.read_sql(query, engine)
        
        if df.empty:
            print("❌ No data found for Dec 23.")
            return

        print(f"\n--- Market Analysis for Dec 23 ---")
        print(f"Total Bars: {len(df)}")
        open_price = df.iloc[0]['open']
        close_price = df.iloc[-1]['close']
        high_price = df['high'].max()
        low_price = df['low'].min()
        
        day_range = high_price - low_price
        day_change = close_price - open_price
        day_change_pct = (day_change / open_price) * 100
        
        print(f"Open: {open_price:.2f}")
        print(f"Close: {close_price:.2f}")
        print(f"High: {high_price:.2f}")
        print(f"Low: {low_price:.2f}")
        print(f"Day Range: {day_range:.2f} points")
        print(f"Net Change: {day_change:.2f} points ({day_change_pct:.2f}%)")
        
        # Volatility Analysis: Average Candle Range
        df['candle_range'] = df['high'] - df['low']
        avg_range = df['candle_range'].mean()
        print(f"Avg Candle Range (1m): {avg_range:.2f}")
        
        # Check specific loss periods from the trade log
        # Trade 1: 00:11 Entry (Long presumably?)
        # Let's see the price action around 00:11
        print("\n--- Insight: Trade 1 Context (00:11) ---")
        context = df[(df['date'] >= '2025-12-23 00:00:00') & (df['date'] <= '2025-12-23 00:30:00')]
        print(context[['date', 'open', 'high', 'low', 'close']].head(20).to_markdown(index=False))
        
        # Check if it was choppy (lots of direction changes)
        df['direction'] = df['close'] > df['open']
        changes = (df['direction'] != df['direction'].shift(1)).sum()
        print(f"\nDirection Changes (Chop Metric): {changes} / {len(df)} bars")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    analyze_day()
