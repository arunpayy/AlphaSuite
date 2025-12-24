import yfinance as yf
import pandas as pd
import sys
import os
from datetime import datetime
from dotenv import load_dotenv

# Add current directory to path to find 'core' module
sys.path.append(os.getcwd())

# 1. Load Environment Variables explicitly
load_dotenv()

# 2. Set Fallback DATABASE_URL if missing
if not os.getenv('DATABASE_URL'):
    # User confirmed port 5433
    print("⚠️ DATABASE_URL not found in .env. Using user-specified default: postgresql://postgres:postgres@localhost:5433/alphasuite")
    os.environ['DATABASE_URL'] = "postgresql://postgres:postgres@localhost:5433/alphasuite"

# 3. Import Core Modules (AFTER env is set)
# We wrap this in try-except to handle cases where the DB is completely inaccessible
try:
    from core.db import get_db, SessionLocal
    # Import IntradayPriceHistory - make sure core/model.py is updated first!
    from core.model import Company, PriceHistory, IntradayPriceHistory
    DB_AVAILABLE = True
except Exception as e:
    print(f"⚠️ Configure DB Error: {e}")
    DB_AVAILABLE = False

def get_or_create_company(session, symbol, market="us"):
    """
    Retrieves a Company by symbol or creates it if it doesn't exist.
    """
    company = session.query(Company).filter(Company.symbol == symbol).first()
    if not company:
        print(f"Creating new company record for {symbol}...")
        company = Company(
            symbol=symbol,
            exchange='Cmdty', # Default for futures
            shortname=f"{symbol} Futures",
            isactive=True,
            market=market
        )
        session.add(company)
        session.commit()
        session.refresh(company)
    return company

def save_to_database(df, ticker, interval):
    """
    Saves the dataframe to the PostgreSQL database.
    Values mapped to IntradayPriceHistory if interval is intraday (containing 'm' or 'h'),
    otherwise PriceHistory.
    """
    if not DB_AVAILABLE:
        print("❌ Database module not loaded. Skipping DB save.")
        return

    db = SessionLocal()
    
    try:
        print(f"Saving {len(df)} records to database for {ticker} ({interval})...")
        
        # 1. Get Company ID
        company = get_or_create_company(db, ticker)
        print(f"Linked to Company ID: {company.id}")

        # Choose Logic based on interval
        is_intraday = 'm' in interval or 'h' in interval
        ModelClass = IntradayPriceHistory if is_intraday else PriceHistory
        print(f"Using Model: {ModelClass.__tablename__}")

        # 2. Prepare records
        records = []
        for index, row in df.iterrows():
            date_val = row['date']
            
            # Simple check for existence
            if is_intraday:
                exists = db.query(ModelClass.id).filter(
                    ModelClass.company_id == company.id,
                    ModelClass.date == date_val,
                    ModelClass.interval == interval # Check interval primarily for intraday
                ).first()
            else:
                 exists = db.query(ModelClass.id).filter(
                    ModelClass.company_id == company.id,
                    ModelClass.date == date_val
                ).first()
            
            if exists:
                continue

            record = ModelClass(
                company_id=company.id,
                date=date_val,
                open=row.get('open'),
                high=row.get('high'),
                low=row.get('low'),
                close=row.get('close'),
                volume=int(row.get('volume', 0)),
            )
            # Add extra fields
            if is_intraday:
                record.interval = interval
            else:
                 record.adjclose = row.get('close')

            records.append(record)
        
        # 3. Bulk Insert
        if records:
            db.bulk_save_objects(records)
            db.commit()
            print(f"✅ Successfully inserted {len(records)} new records.")
        else:
            print("⚠️ No new records to insert (duplicates skipped).")

    except Exception as e:
        db.rollback()
        print(f"❌ Database error: {e}")
        print("💡 Hint: Make sure your PostgreSQL server is running and accessible.")
    finally:
        db.close()

def download_intraday_data(ticker="SPY", interval="5m", period="60d", save_db=True):
    print(f"Downloading {ticker} data (Interval: {interval}, Period: {period})...")
    data = yf.download(ticker, interval=interval, period=period, progress=False)
    
    if data.empty:
        print("No data found.")
        return

    # Flatten MultiIndex columns if present
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = [col[0] for col in data.columns]
        
    reset_data = data.reset_index()
    
    # Ensure Datetime column is named 'date' for PyBroker or generic usage
    if 'Datetime' in reset_data.columns:
        reset_data.rename(columns={'Datetime': 'date'}, inplace=True)
    elif 'Date' in reset_data.columns:
         reset_data.rename(columns={'Date': 'date'}, inplace=True)

    # Standardize column names to lowercase
    reset_data.columns = [c.lower() for c in reset_data.columns]
    
    # Save to CSV
    filename = f"{ticker}_{interval}.csv"
    reset_data.to_csv(filename, index=False)
    print(f"Saved {len(reset_data)} rows to {filename}")

    # Save to DB
    if save_db:
        save_to_database(reset_data, ticker, interval)

import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Download intraday data')
    parser.add_argument('--ticker', type=str, default='SPY', help='Ticker symbol')
    parser.add_argument('--interval', type=str, default='5m', help='Data interval')
    parser.add_argument('--period', type=str, default='60d', help='Data period')
    parser.add_argument('--no-db', action='store_true', help='Skip saving to database')
    args = parser.parse_args()
    
    download_intraday_data(ticker=args.ticker, interval=args.interval, period=args.period, save_db=not args.no_db)
