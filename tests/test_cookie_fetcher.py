import sys, logging
sys.path.insert(0, '.')
logging.basicConfig(level=logging.DEBUG, format='%(levelname)s: %(message)s')
from src.cookie_fetcher import try_fetch_credentials

async def test():
    creds = await try_fetch_credentials()
    if creds.get('cookie'):
        print(f'[OK] Cookie:\n--------------\n{creds["cookie"]}\n--------------\n')
        print(f'[OK] UA:\n--------------\n{creds.get("user_agent", "N/A")}\n--------------\n')
    else:
        print('[FAIL] Could not get cookies (Chrome might be running or not logged into B站)')

if __name__ == "__main__":
    import asyncio
    asyncio.run(test())