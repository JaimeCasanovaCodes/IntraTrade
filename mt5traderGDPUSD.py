import time
from datetime import datetime
import numpy as np
import pandas as pd
import MetaTrader5 as mt5

# ================== USER SETTINGS ==================
SYMBOL        = "GBPUSD.sim"         # Prefer a real demo symbol if possible (e.g., "GBPUSD")
TIMEFRAME     = mt5.TIMEFRAME_M15
BARS_LOOKBACK = 1000

RISK_PCT      = 0.01            # 0.5% equity risk per trade
SL_MULT       = 1.5
TP_MULT       = 4.5

EMA_FAST      = 50
EMA_SLOW      = 200
RSI_PERIOD    = 14
RSI_BUY       = 30               # keep your preferred values; example: 35/65 works well for many
RSI_SELL      = 65

# Session control (broker/server hour)
USE_SESSION_FILTER = False
SESSION_START = 0
SESSION_END   = 24

MAGIC         = 20251025
DEVIATION     = 20               # max price slippage (points) for order_send

# Optional filters
TREND_K            = 0.15        # require EMA gap >= 0.30 * ATR to avoid chop
USE_SPREAD_FILTER  = True
MAX_SPREAD_POINTS  = 30          # skip trade if spread > 30 points (≈3.0 pips on 5-digit)

# ========== NEW: EMA SLOPE FILTER ==========
# Sign-only gating: if ema_slow slope > 0, only BUY; if < 0, only SELL.
# If you want a magnitude filter, set EMA_SLOPE_MIN > 0 (in price units).
USE_EMA_SLOPE_FILTER = True
EMA_SLOPE_MIN        = 0.0        # 0 = sign-only; e.g., 0.00002 to demand some trend strength

# ========== NEW: Trailing Stop Settings ==========
# Stage 1: Move SL to break-even (entry) after +1R
TRAIL_BE_AFTER_R      = 1.0
# Stage 2: After +2R, trail by k*ATR behind price
TRAIL_ATR_AFTER_R     = 2.0
TRAIL_ATR_MULT        = 1.0       # trail distance = 1 * ATR

# Debug
DEBUG = True

# ================== HELPERS ==================
def ensure_initialized():
    if not mt5.initialize():
        raise RuntimeError(f"MT5 initialize() failed: {mt5.last_error()}")
    ti = mt5.terminal_info()
    ai = mt5.account_info()
    if ai is None:
        raise RuntimeError("No account_info(). Are you logged in to MT5?")
    tradeapi = getattr(ti, "tradeapi_mode", "N/A")
    print(f"[INIT] Connected: {ai.name} | balance={ai.balance:.2f} | server={ai.server}")
    print(f"[INIT] trade_allowed={ti.trade_allowed} | tradeapi_mode={tradeapi} | account_trade_mode={ai.trade_mode}")
    if SYMBOL.endswith(".sim"):
        print("[WARN] You are using a '.sim' symbol. Some brokers do NOT allow API trading on simulated symbols.")


def _sym_attr(si, primary, alt=None, default=0):
    """Safely get a SymbolInfo attribute with an optional alias and default."""
    v = getattr(si, primary, None)
    if v is None and alt is not None:
        v = getattr(si, alt, None)
    return default if v is None else v


def close_all_positions(symbol=None, retries=3):
    """Close all open positions (netting) for a symbol or all symbols."""
    poss = mt5.positions_get() if symbol is None else mt5.positions_get(symbol=symbol)
    if not poss:
        print("[CLOSE] No positions to close.")
        return True
    ok = True
    for p in poss:
        side = "BUY" if p.type == mt5.POSITION_TYPE_BUY else "SELL"
        opp_type = mt5.ORDER_TYPE_SELL if p.type == mt5.POSITION_TYPE_BUY else mt5.ORDER_TYPE_BUY
        si = mt5.symbol_info(p.symbol)
        if not si or not si.visible:
            mt5.symbol_select(p.symbol, True)
        # use current bid/ask
        tick = mt5.symbol_info_tick(p.symbol)
        if not tick:
            print(f"[CLOSE] No tick for {p.symbol}")
            ok = False
            continue
        price = tick.bid if opp_type == mt5.ORDER_TYPE_SELL else tick.ask
        req = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": p.symbol,
            "volume": p.volume,
            "type": opp_type,
            "position": p.ticket,          # important in netting mode
            "price": price,
            "deviation": DEVIATION,
            "magic": MAGIC,
            "comment": "CLOSE_ALL",
            "type_time": mt5.ORDER_TIME_GTC,
        }
        res = None
        for _ in range(retries):
            res = mt5.order_send(req)
            if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                print(f"[CLOSE] Closed {side} {p.symbol} vol={p.volume} at {price}")
                break
            time.sleep(0.2)
        if not res or res.retcode != mt5.TRADE_RETCODE_DONE:
            print(f"[CLOSE] Failed to close {p.symbol}: ret={getattr(res,'retcode',None)}")
            ok = False
    return ok

def cancel_all_pending(symbol=None):
    """Cancel all pending orders for a symbol or all symbols."""
    orders = mt5.orders_get() if symbol is None else mt5.orders_get(symbol=symbol)
    if not orders:
        print("[CANCEL] No pending orders to cancel.")
        return True
    ok = True
    for o in orders:
        req = {"action": mt5.TRADE_ACTION_REMOVE, "order": o.ticket, "magic": MAGIC, "comment": "CLOSE_ALL"}
        res = mt5.order_send(req)
        if res and res.retcode == mt5.TRADE_RETCODE_DONE:
            print(f"[CANCEL] Removed pending {o.symbol} #{o.ticket}")
        else:
            print(f"[CANCEL] Failed to remove {o.symbol} #{o.ticket}: ret={getattr(res,'retcode',None)}")
            ok = False
    return ok

def close_all(symbol=None):
    """Convenience: cancel pendings first, then close positions."""
    a = cancel_all_pending(symbol)
    b = close_all_positions(symbol)
    return a and b



def dump_symbol_limits(symbol):
    si = mt5.symbol_info(symbol)
    if not si:
        print("[DIAG] symbol not found")
        return
    stops_pts  = _sym_attr(si, "stops_level",  "trade_stops_level", 0)
    freeze_pts = _sym_attr(si, "freeze_level", "trade_freeze_level", 0)
    fill_mode  = getattr(si, "filling_mode", "N/A")
    trade_mode = getattr(si, "trade_mode", "N/A")
    exec_mode  = getattr(si, "execution_mode", "N/A") if hasattr(si, "execution_mode") else "N/A"

    print(
        f"[DIAG] {si.name}: stops_level={stops_pts} pts, freeze_level={freeze_pts} pts, "
        f"point={si.point}, min_lot={si.volume_min}, step={si.volume_step}, "
        f"trade_mode={trade_mode}, execution_mode={exec_mode}, filling_mode={fill_mode}"
    )


def get_rates(symbol, timeframe, count):
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, count)
    if rates is None or len(rates) == 0:
        return None
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_localize(None)
    df = df[["time", "open", "high", "low", "close", "tick_volume"]]
    df.rename(columns={"tick_volume": "volume"}, inplace=True)
    df.set_index("time", inplace=True)
    return df

def ema(series, span):
    return series.ewm(span=span, adjust=False).mean()

def rsi(series, period=14):
    delta = series.diff()
    up   = np.where(delta > 0,  delta, 0.0)
    down = np.where(delta < 0, -delta, 0.0)
    roll_up   = pd.Series(up,   index=series.index).ewm(alpha=1/period, adjust=False).mean()
    roll_down = pd.Series(down, index=series.index).ewm(alpha=1/period, adjust=False).mean()
    rs = roll_up / (roll_down + 1e-12)
    return 100 - (100 / (1 + rs))

def atr(df, period=14):
    tr1 = (df["high"] - df["low"]).abs()
    tr2 = (df["high"] - df["close"].shift(1)).abs()
    tr3 = (df["low"]  - df["close"].shift(1)).abs()
    tr  = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.ewm(alpha=1/period, adjust=False).mean()

def in_session(ts, start_h, end_h):
    h = ts.hour
    return (h >= start_h) and (h < end_h)

def current_positions_for(symbol):
    poss = mt5.positions_get(symbol=symbol)
    return [] if poss is None else list(poss)

def money_per_point_for_1lot(symbol_info):
    tv = symbol_info.trade_tick_value
    ts = symbol_info.trade_tick_size
    pt = symbol_info.point
    if ts == 0:
        return 0.0
    return tv * (pt / ts)

def round_volume(symbol_info, lots):
    step = symbol_info.volume_step or 0.01
    minv = symbol_info.volume_min or 0.01
    maxv = symbol_info.volume_max or 100.0
    steps = round(lots / step)
    lots  = steps * step
    lots  = max(minv, min(maxv, lots))
    decimals = max(0, str(step)[::-1].find('.'))
    return float(f"{lots:.{decimals}f}")

def spread_points(symbol):
    tick = mt5.symbol_info_tick(symbol)
    si = mt5.symbol_info(symbol)
    if tick is None or si is None:
        return None
    return int(round((tick.ask - tick.bid) / si.point))

def compute_indicators(df):
    df = df.copy()
    df["ema_fast"] = ema(df["close"], EMA_FAST)
    df["ema_slow"] = ema(df["close"], EMA_SLOW)
    df["rsi"]      = rsi(df["close"], RSI_PERIOD)
    df["atr"]      = atr(df, 14)
    # NEW: ema_slow slope for filter (use last closed bar vs prior)
    df["ema_slow_slope"] = df["ema_slow"].diff()
    df.dropna(inplace=True)
    return df

def debug_bar(df, symbol):
    if not DEBUG: return
    row = df.iloc[-2]
    sp = spread_points(symbol)
    print(
        f"[BAR] {df.index[-2]} "
        f"close={row['close']:.5f} "
        f"emaF={row['ema_fast']:.5f} emaS={row['ema_slow']:.5f} "
        f"slopeS={row['ema_slow_slope']:.6f} "
        f"rsi={row['rsi']:.1f} atr={row['atr']:.5f} "
        f"spread_pts={sp}"
    )

def ema_slope_allows(side, slope, slope_min=0.0):
    """Sign-only or magnitude+sign filter."""
    if slope is None: return False
    if side == "BUY":
        return (slope > 0) and (abs(slope) >= slope_min)
    else:
        return (slope < 0) and (abs(slope) >= slope_min)

def compute_signal(df):
    """Return 'BUY' / 'SELL' / None on the last CLOSED bar."""
    if len(df) < 3:
        if DEBUG: print("[SKIP] not enough bars")
        return None

    t   = df.index[-2]
    row = df.iloc[-2]
    prev= df.iloc[-3]

    if USE_SESSION_FILTER and not in_session(t, SESSION_START, SESSION_END):
        if DEBUG: print("[SKIP] out-of-session", t)
        return None

    # trend + pullback
    uptrend    = row["close"] > row["ema_slow"]
    downtrend  = row["close"] < row["ema_slow"]
    pull_long  = row["close"] < row["ema_fast"]
    pull_short = row["close"] > row["ema_fast"]

    # anti-chop: require EMA separation vs ATR
    ema_gap = abs(row["ema_fast"] - row["ema_slow"])
    if row["atr"] > 0 and ema_gap <= TREND_K * row["atr"]:
        if DEBUG: print(f"[SKIP] chop: ema_gap={ema_gap:.5f} < {TREND_K}*ATR={TREND_K*row['atr']:.5f}")
        return None

    # RSI crosses (levels are params)
    rsi_cross_up   = (prev["rsi"] < RSI_BUY)  and (row["rsi"] >= RSI_BUY)
    rsi_cross_down = (prev["rsi"] > RSI_SELL) and (row["rsi"] <= RSI_SELL)

    # EMA slope gate (NEW)
    slope = row["ema_slow_slope"]

    # BUY
    if uptrend and pull_long and rsi_cross_up:
        if (not USE_EMA_SLOPE_FILTER) or ema_slope_allows("BUY", slope, EMA_SLOPE_MIN):
            return "BUY"

    # SELL
    if downtrend and pull_short and rsi_cross_down:
        if (not USE_EMA_SLOPE_FILTER) or ema_slope_allows("SELL", slope, EMA_SLOPE_MIN):
            return "SELL"

    if DEBUG: print("[SKIP] no setup on last bar")
    return None

def calc_order_levels(entry_price, atr_val, signal):
    """Desired SL/TP before broker compliance padding."""
    if signal == "BUY":
        sl = entry_price - SL_MULT * atr_val
        tp = entry_price + TP_MULT * atr_val
    else:
        sl = entry_price + SL_MULT * atr_val
        tp = entry_price - TP_MULT * atr_val
    return sl, tp

# ---------- compliance helpers ----------
def min_stop_distance_price(si):
    """Return broker minimum stop distance in price. Fall back for .sim feeds."""
    stops_pts = _sym_attr(si, "stops_level", "trade_stops_level", 0)
    if (stops_pts or 0) > 0:
        return float(stops_pts) * float(si.point)
    # Fallback for feeds that don't report it (common on .sim):
    conservative_pts = 300   # ≈ 30 pips on 5-digit symbols; raise to 500 if you still get 10016
    return conservative_pts * float(si.point)


def pad_levels_to_min_distance(entry, sl, tp, si, signal, pad_factor=1.1):
    """Ensure SL/TP are at least min distance away. pad_factor adds a bit more safety."""
    min_dist = max(min_stop_distance_price(si), 0.0) * pad_factor
    if signal == "BUY":
        if sl > 0 and (entry - sl) < min_dist: sl = entry - min_dist
        if tp > 0 and (tp - entry) < min_dist: tp = entry + min_dist
    else:
        if sl > 0 and (sl - entry) < min_dist: sl = entry + min_dist
        if tp > 0 and (entry - tp) < min_dist: tp = entry - min_dist
    return sl, tp

def wait_for_position(symbol, timeout=5.0):
    """Wait up to timeout seconds for a netting position to appear."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        poss = mt5.positions_get(symbol=symbol)
        if poss:
            return poss[0]
        time.sleep(0.2)
    return None

def modify_sl_tp(position_ticket, sl, tp, symbol):
    req = {
        "action": mt5.TRADE_ACTION_SLTP,
        "symbol": symbol,
        "position": position_ticket,
        "sl": sl if sl > 0 else 0.0,
        "tp": tp if tp > 0 else 0.0,
        "magic": MAGIC,
        "comment": "SET_SLTP",
    }
    return mt5.order_send(req)

# ---------- order send (smart) ----------
def order_send_smart(base):
    """
    1) Try WITHOUT type_filling (like manual trades).
    2) If still failing with 10030, try explicit modes.
    """
    req = dict(base); req.pop("type_filling", None)
    res = mt5.order_send(req)
    if res and res.retcode == mt5.TRADE_RETCODE_DONE: return res
    if res and res.retcode != 10030: return res

    for m in (mt5.ORDER_FILLING_FOK, mt5.ORDER_FILLING_IOC, mt5.ORDER_FILLING_RETURN):
        req = dict(base); req["type_filling"] = m
        res = mt5.order_send(req)
        if res and res.retcode == mt5.TRADE_RETCODE_DONE: return res
        if res and res.retcode != 10030: return res
    return res

def place_market_order(symbol, order_type, lots, sl, tp, price=None, deviation=20, magic=0, comment=""):
    """
    Place order robustly:
    - First, try to open WITH SL/TP padded to stops_level.
    - If 10016 (Invalid stops), open BARE, then modify SL/TP afterward.
    """
    si = mt5.symbol_info(symbol)
    if price is None:
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            print("[ORDER] No tick for symbol"); return None
        price = tick.ask if order_type == mt5.ORDER_TYPE_BUY else tick.bid

    signal = "BUY" if order_type == mt5.ORDER_TYPE_BUY else "SELL"
    sl_adj, tp_adj = pad_levels_to_min_distance(price, sl, tp, si, signal)

    base = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": lots,
        "type": order_type,
        "price": price,
        "sl": sl_adj,
        "tp": tp_adj,
        "deviation": deviation,
        "magic": magic,
        "comment": comment,
        "type_time": mt5.ORDER_TIME_GTC,
    }
    res = order_send_smart(base)
    if res and res.retcode == mt5.TRADE_RETCODE_DONE:
        return res

    if res and res.retcode == mt5.TRADE_RETCODE_INVALID_STOPS:
        print("[ORDER] Invalid stops on open; retrying bare and will modify...")
        base_bare = dict(base); base_bare["sl"] = 0.0; base_bare["tp"] = 0.0
        res_open = order_send_smart(base_bare)
        if not res_open or res_open.retcode != mt5.TRADE_RETCODE_DONE:
            return res_open
        pos = wait_for_position(symbol, timeout=5.0)
        if not pos:
            print("[ORDER] Could not find live position to modify SL/TP.")
            return res_open
        entry = pos.price_open
        sl_final, tp_final = pad_levels_to_min_distance(entry, sl, tp, si, signal, pad_factor=1.2)
        mod = modify_sl_tp(pos.ticket, sl_final, tp_final, symbol)
        print("[ORDER] Modify SL/TP retcode:", getattr(mod, "retcode", None), "| last_error:", mt5.last_error())
        return res_open

    return res  # some other error

# ========== NEW: TRAILING STOP MANAGER ==========
def manage_trailing_stop(si, df, symbol):
    """Move SL to BE at +1R, then trail by ATR after +2R."""
    poss = mt5.positions_get(symbol=symbol)
    if not poss: return
    pos = poss[0]

    # Use last CLOSED bar ATR for stability
    if df is None or len(df) < 3: return
    row_prev = df.iloc[-2]  # last closed bar
    atr_val  = float(row_prev["atr"])
    min_dist = max(min_stop_distance_price(si), 0.0) * 1.1  # pad 10%

    tick = mt5.symbol_info_tick(symbol)
    if not tick: return

    entry = pos.price_open
    sl    = pos.sl
    tp    = pos.tp
    lots  = pos.volume
    side  = "BUY" if pos.type == mt5.POSITION_TYPE_BUY else "SELL"

    # 1R based on initial SL distance
    if sl <= 0.0:
        return  # we require an SL to compute R
    R = abs(entry - sl)

    # Current favorable move and target thresholds
    if side == "BUY":
        px        = tick.bid   # conservative
        move      = px - entry
        be_level  = entry
        trail_ref = px - (TRAIL_ATR_MULT * atr_val)
        # Ensure trail doesn't go below BE
        trail_sl  = max(be_level, trail_ref)
        # Respect min distance
        if (entry - sl) < min_dist:
            sl = entry - min_dist  # normalize R min
            R  = abs(entry - sl)
    else:
        px        = tick.ask
        move      = entry - px
        be_level  = entry
        trail_ref = px + (TRAIL_ATR_MULT * atr_val)
        trail_sl  = min(be_level, trail_ref)
        if (sl - entry) < min_dist:
            sl = entry + min_dist
            R  = abs(entry - sl)

    # Stage 1: move to BE at +1R
    improved = False
    if move >= TRAIL_BE_AFTER_R * R:
        if side == "BUY":
            new_sl = max(sl, be_level)  # never worsen SL
            # respect min distance
            if (entry - new_sl) < min_dist:
                new_sl = entry - min_dist
        else:
            new_sl = min(sl, be_level)
            if (new_sl - entry) < min_dist:
                new_sl = entry + min_dist

        if new_sl != sl:
            res = modify_sl_tp(pos.ticket, new_sl, tp, symbol)
            if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                print(f"[TRAIL] Moved SL to BE: {new_sl:.5f}")
                sl = new_sl
                improved = True

    # Stage 2: trail by ATR after +2R
    if move >= TRAIL_ATR_AFTER_R * R:
        if side == "BUY":
            new_sl = max(sl, trail_sl)
            # keep min distance
            if (entry - new_sl) < min_dist:
                new_sl = entry - min_dist
        else:
            new_sl = min(sl, trail_sl)
            if (new_sl - entry) < min_dist:
                new_sl = entry + min_dist

        if new_sl != sl:
            res = modify_sl_tp(pos.ticket, new_sl, tp, symbol)
            if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                print(f"[TRAIL] ATR trail update: {new_sl:.5f}")
                improved = True

    if DEBUG and not improved:
        print("[TRAIL] No SL change (conditions not met or no improvement).")

# -------- one-time test trade to verify execution --------
def fire_test_trade(symbol=SYMBOL):
    si = mt5.symbol_info(symbol)
    tick = mt5.symbol_info_tick(symbol)
    if not si or not tick:
        print("[TEST] No symbol/tick."); return
    lots = round_volume(si, si.volume_min)
    price = tick.ask
    # wide SL/TP for compliance
    min_dist = max(min_stop_distance_price(si), 0.0001)
    sl = price - 5 * min_dist
    tp = price + 5 * min_dist
    res = place_market_order(symbol, mt5.ORDER_TYPE_BUY, lots, sl, tp,
                             price=price, deviation=DEVIATION,
                             magic=MAGIC, comment="TEST_TRADE")
    print("[TEST] retcode:", getattr(res, "retcode", None), "| res:", res, "| last_error:", mt5.last_error())

# ================== MAIN LOOP ==================
def calc_lot_size(equity, sl_price, entry_price, symbol_info):
    """Risk-based lot size = (equity*RISK_PCT) / money risk per lot."""
    point = symbol_info.point
    stop_points = abs(entry_price - sl_price) / point
    # money per point for 1 lot
    tv = symbol_info.trade_tick_value
    ts = symbol_info.trade_tick_size
    pt = symbol_info.point
    money_per_point = 0.0 if ts == 0 else tv * (pt / ts)
    if stop_points <= 0 or money_per_point <= 0:
        return symbol_info.volume_min
    risk_usd = equity * RISK_PCT
    lots = risk_usd / (stop_points * money_per_point)
    # round to broker step & clamp
    step = symbol_info.volume_step or 0.01
    minv = symbol_info.volume_min or 0.01
    maxv = symbol_info.volume_max or 100.0
    lots = round(lots / step) * step
    lots = max(minv, min(maxv, lots))
    # format to step precision
    decimals = max(0, str(step)[::-1].find('.'))
    return float(f"{lots:.{decimals}f}")



def main():
    ensure_initialized()
    #fire_test_trade()

    si = mt5.symbol_info(SYMBOL)
    if si is None:
        raise RuntimeError(f"Symbol {SYMBOL} not found. Show it in Market Watch.")
    if not si.visible:
        mt5.symbol_select(SYMBOL, True)
    dump_symbol_limits(SYMBOL)

    last_bar_time = None
    print("[LOOP] Starting... (Ctrl+C to stop)")

    while True:
        try:
            df = get_rates(SYMBOL, TIMEFRAME, BARS_LOOKBACK)
            if df is None or len(df) < 300:
                time.sleep(2)
                continue

            cur_bar_time = df.index[-1]
            if last_bar_time is None:
                last_bar_time = cur_bar_time
                time.sleep(1)
                continue
            if cur_bar_time == last_bar_time:
                # while waiting for new bar, manage trailing stop on open positions
                manage_trailing_stop(si, compute_indicators(df), SYMBOL)
                time.sleep(1)
                continue

            # new bar formed
            last_bar_time = cur_bar_time
            df = compute_indicators(df)
            debug_bar(df, SYMBOL)

            # Manage trailing stop if already in a position, then skip new entries this bar
            if current_positions_for(SYMBOL):
                manage_trailing_stop(si, df, SYMBOL)
                continue

            # optional spread filter
            if USE_SPREAD_FILTER:
                sp = spread_points(SYMBOL)
                if sp is None:
                    time.sleep(1); continue
                if sp > MAX_SPREAD_POINTS:
                    print(f"[SPREAD] {sp} pts > {MAX_SPREAD_POINTS}, skipping this bar.")
                    continue

            sig = compute_signal(df)
            if sig is None:
                continue

            # use live tick for entry
            tick = mt5.symbol_info_tick(SYMBOL)
            if tick is None:
                continue
            entry_price = tick.ask if sig == "BUY" else tick.bid

            # levels w/ min stop distance
            atr_val = float(df.iloc[-2]["atr"])
            desired_sl, desired_tp = calc_order_levels(entry_price, atr_val, sig)

            # lot sizing
            ai = mt5.account_info()
            lots = calc_lot_size(ai.equity, desired_sl, entry_price, si)
            if lots <= 0:
                print("[SIZE] Lot calc <= 0, skipping trade.")
                continue

            order_type = mt5.ORDER_TYPE_BUY if sig == "BUY" else mt5.ORDER_TYPE_SELL
            res = place_market_order(
                SYMBOL, order_type, lots, desired_sl, desired_tp,
                price=entry_price, deviation=DEVIATION,
                magic=MAGIC, comment=f"{sig} EA M15 EMA/RSI/ATR + Slope + Trail"
            )

            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            if res is None:
                print(f"[{ts}] order_send: None")
                continue

            print(f"[{ts}] signal={sig} lots={lots:.2f} price={entry_price:.5f} -> ret={res.retcode}")
            if res.retcode != mt5.TRADE_RETCODE_DONE:
                print("   Result:", res, " last_error:", mt5.last_error())

        except KeyboardInterrupt:
            print("[STOP] Stopping by user.")
            break
        except Exception as e:
            print("[ERR]", e)
            time.sleep(2)

    mt5.shutdown()

import sys

if __name__ == "__main__":
    # Usage examples:
    #   python mt5traderGDPUSD.py           -> run the algo
    #   python mt5traderGDPUSD.py --close   -> cancel pending + close all positions (all symbols)
    #   python mt5traderGDPUSD.py --close GBPUSD.sim  -> only that symbol
    if len(sys.argv) > 1 and sys.argv[1] == "--close":
        ensure_initialized()
        sym = sys.argv[2] if len(sys.argv) > 2 else None
        dump_symbol_limits(sym or SYMBOL)
        close_all(sym)
        mt5.shutdown()
    else:
        main()