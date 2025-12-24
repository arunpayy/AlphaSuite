import os
import sys
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

# Add current directory to path
sys.path.append(os.getcwd())

def check_db():
    print("Checking database for NQ data...")
    
    load_dotenv()
    
    # Check for DATABASE_URL
    url = os.getenv("DATABASE_URL")
    print(f"DEBUG: DATABASE_URL value: {url}")
    
    candidates = []
    if url:
        candidates.append(url)
    
    # Add failover candidates - Prioritize 5433
    candidates.extend([
        "postgresql://postgres:postgres@localhost:5433/alphasuite",
        "postgresql://postgres:password@localhost:5433/alphasuite",
        "postgresql://postgres:postgres@localhost:5432/alphasuite",
        "postgresql://postgres:password@localhost:5432/alphasuite"
    ])

    engine = None
    connection = None
    
    for candidate in candidates:
        try:
            print(f"🔄 Trying connection URL: {candidate}")
            eng = create_engine(candidate)
            conn = eng.connect()
            print("✅ Connection succeed!")
            engine = eng
            connection = conn
            # Update env for subsequent imports
            os.environ["DATABASE_URL"] = candidate
            break
        except Exception as e:
            print(f"❌ Failed: {e}")
            continue
            
    if not connection:
        print("❌ Could not connect to any database.")
        sys.exit(1)

    # 3. Setup Session
    Session = sessionmaker(bind=engine)
    session = Session()

    # 4. Check for Company
    print("\nSearching for 'NQ=F' in 'company' table...")
    try:
        from core.model import Company, PriceHistory, IntradayPriceHistory
        company = session.query(Company).filter(Company.symbol == 'NQ=F').first()
        
        if not company:
            print("❌ Company 'NQ=F' not found in database.")
            return

        print(f"✅ Found Company: {company.symbol} (ID: {company.id})")
        print(f"   Name: {company.shortname}")
        print(f"   Exchange: {company.exchange}")

        # 5. Check Price History (Daily)
        print(f"\nChecking 'price_history' (Daily)...")
        daily_count = session.query(PriceHistory).filter(PriceHistory.company_id == company.id).count()
        print(f"ℹ️ Total Daily records: {daily_count}")

        # 6. Check Intraday Price History
        print(f"\nChecking 'price_history_intraday' (1m/5m)...")
        intraday_count = session.query(IntradayPriceHistory).filter(IntradayPriceHistory.company_id == company.id).count()
        print(f"ℹ️ Total Intraday records: {intraday_count}")
        
        if intraday_count > 0:
            from sqlalchemy import func
            # Count by Interval
            breakdown = session.query(IntradayPriceHistory.interval, func.count(IntradayPriceHistory.id)).filter(IntradayPriceHistory.company_id == company.id).group_by(IntradayPriceHistory.interval).all()
            print(f"   Breakdown: {breakdown}")
            
            latest = session.query(IntradayPriceHistory).filter(IntradayPriceHistory.company_id == company.id).order_by(IntradayPriceHistory.date.desc()).first()
            print(f"✅ Data confirmed! Latest record: {latest.date} | Close: {latest.close} | Interval: {latest.interval}")
        else:
            print("⚠️ No intraday records found.")

    except Exception as e:
        print(f"❌ Error querying data: {e}")
    finally:
        session.close()

if __name__ == "__main__":
    check_db()
