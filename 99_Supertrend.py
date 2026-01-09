import pandas as pd
import pandas_ta as ta
import ssl
from urllib import request
import yfinance as yf
import vectorbt as vbt
import numpy as np

def get_fundamental_data():
    """
    Fetches fundamental stock data from isyatirim.com.tr.
    Note: This function uses an unverified SSL context and might be unstable
    if the website structure changes.
    """
    url = "https://www.isyatirim.com.tr/tr-tr/analiz/hisse/Sayfalar/Temel-Degerler-Ve-Oranlar.aspx#page-1"
    context = ssl._create_unverified_context()
    response = request.urlopen(url, context=context)
    html = response.read()

    # The table is read directly from the HTML. This is fragile.
    all_tables = pd.read_html(html, decimal=',', thousands='.')
    stock_table = all_tables[6]
    return stock_table

def calculate_supertrend(data, sensitivity=3, atr_period=14):
    """
    Calculates the Supertrend indicator and trading signals using pandas_ta.
    """
    supertrend_data = data.copy()

    # Calculate Supertrend using pandas_ta
    supertrend_indicator = ta.supertrend(
        high=supertrend_data['High'],
        low=supertrend_data['Low'],
        close=supertrend_data['Adj Close'],
        length=atr_period,
        multiplier=sensitivity
    )

    supertrend_data = supertrend_data.join(supertrend_indicator)

    # The entry signal is when the direction changes from -1 (downtrend) to 1 (uptrend).
    # The exit signal is when the direction changes from 1 (uptrend) to -1 (downtrend).
    # We use diff() to see the change in direction.
    # A change from -1 to 1 results in a diff of 2.
    # A change from 1 to -1 results in a diff of -2.
    st_dir_col_name = f'SUPERTd_{atr_period}_{float(sensitivity)}'
    direction_diff = supertrend_data[st_dir_col_name].diff()

    supertrend_data['Entry'] = (direction_diff == 2)
    supertrend_data['Exit'] = (direction_diff == -2)

    return supertrend_data

# --- Main Execution ---
stock_summary = get_fundamental_data()
stocks = stock_summary['Kod'].values.tolist()

COLUMN_NAMES = [
    'Hisse Adı', 'Kazanma Oranı[%]', 'Sharpe Oranı', 'Ort. Kazanma Oranı [%]',
    'Ort Kazanma Süresi', 'Ort. Kayıp Oranı [%]', 'Ort Kayıp Süresi',
    'Giriş Sinyali', 'Çıkış Sinyali'
]
signals_df = pd.DataFrame(columns=COLUMN_NAMES)

for stock_code in stocks:
    try:
        sensitivity = 3
        atr_period = 14

        # Download stock data
        stock_data = yf.download(
            stock_code + '.IS',
            period='2y',
            interval='1d',
            progress=False
        )

        if stock_data.empty:
            print(f"No data for {stock_code}. Skipping.")
            continue

        # Calculate Supertrend and signals
        supertrend_data = calculate_supertrend(stock_data, sensitivity, atr_period)

        # Backtest the strategy
        portfolio_settings = {'init_cash': 100, 'freq': 'D', 'direction': 'longonly', 'accumulate': True}
        pf = vbt.Portfolio.from_signals(
            supertrend_data['Adj Close'],
            entries=supertrend_data['Entry'],
            exits=supertrend_data['Exit'],
            **portfolio_settings
        )
        stats = pf.stats()

        # Check for recent buy/sell signals
        last_two_signals = supertrend_data.tail(2).reset_index()
        is_buy_signal = not last_two_signals.loc[0, 'Entry'] and last_two_signals.loc[1, 'Entry']
        is_sell_signal = not last_two_signals.loc[0, 'Exit'] and last_two_signals.loc[1, 'Exit']

        # Append results to the DataFrame
        new_row = [
            stock_code,
            round(stats.loc['Win Rate [%]'], 2),
            round(stats.loc['Sharpe Ratio'], 2),
            round(stats.loc['Avg Winning Trade [%]'], 2),
            str(stats.loc['Avg Winning Trade Duration']),
            round(stats.loc['Avg Losing Trade [%]'], 2),
            str(stats.loc['Avg Losing Trade Duration']),
            str(is_buy_signal),
            str(is_sell_signal)
        ]

        signals_df.loc[len(signals_df)] = new_row
        print(f"Processed: {new_row}")

        # If there's a buy signal, save the backtest plot
        if is_buy_signal:
            pf.plot(subplots=['orders', 'trades', 'drawdowns', 'trade_pnl', 'cum_returns']).write_image(f"{stock_code}_Backtest.png")

    except Exception as e:
        print(f"Could not process {stock_code}. Reason: {e}")

# Save and display stocks with a current buy signal
buy_signals_df = signals_df[signals_df['Giriş Sinyali'] == 'True']
print("\n--- Stocks with Buy Signal ---")
print(buy_signals_df)

# Save the results to a CSV file
if not buy_signals_df.empty:
    buy_signals_df.to_csv("buy_signals.csv", index=False)
    print("\nResults saved to buy_signals.csv")
