from stockdex import Ticker
import hvplot.pandas
import holoviews as hv
import numpy as np
import pandas as pd
import panel as pn
import pandas_ta as ta

from bokeh.models import CrosshairTool

linked_crosshair = CrosshairTool(dimensions="both",line_color="grey")

# Full fetch range and default visible window (1/5 of full range)
MAX_PERIOD = {
    '1d': '10y',
    '1h': '2y',
    '5m': '1mo',
    '1m': '5d',
}

DEFAULT_WINDOW = {
    '1d': '2y',
    '1h': '5mo',
    '5m': '6d',
    '1m': '1d',
}

# Approximate default window in calendar days (for computing x_min)
_WINDOW_DAYS = {
    '1d': 2 * 365,
    '1h': 5 * 30,
    '5m': 6,
    '1m': 1,
}


def _hook_crosshair(plot, element):
    plot.state.add_tools(linked_crosshair)


def _make_tick_formatter(timestamp_map: dict):
    """Return a Bokeh hook that maps integer x-ticks to datetime strings."""
    js_map = str(timestamp_map)

    def hook(plot, element):
        from bokeh.models import CustomJSTickFormatter
        plot.handles['xaxis'].formatter = CustomJSTickFormatter(code=f"""
            var m = {js_map};
            var ts = m[tick];
            if (ts) {{
                var d = new Date(ts);
                return d.toISOString().slice(0, 16).replace('T', ' ');
            }}
            return tick;
        """)

    return hook


# ── S/R (LuxAlgo-style) ────────────────────────────────────────────────

def calculate_sr_luxalgo(data, left_bars=15, right_bars=15, volume_thresh=20):
    high, low = data['high'].values, data['low'].values
    open_, close = data['open'].values, data['close'].values
    volume = data['volume'].values.astype(float)
    n = len(data)

    pivot_high = np.full(n, np.nan)
    pivot_low = np.full(n, np.nan)

    for i in range(left_bars, n - right_bars):
        win_h = high[i - left_bars: i + right_bars + 1]
        win_l = low[i - left_bars: i + right_bars + 1]
        if high[i] == np.max(win_h):
            pivot_high[i] = high[i]
        if low[i] == np.min(win_l):
            pivot_low[i] = low[i]

    resistance = pd.Series(pivot_high).ffill().shift(1).values
    support = pd.Series(pivot_low).ffill().shift(1).values

    vol_s = pd.Series(volume)
    osc = (100 * (vol_s.ewm(span=5, adjust=False).mean()
                   - vol_s.ewm(span=10, adjust=False).mean())
           / vol_s.ewm(span=10, adjust=False).mean()).values

    breaks = []
    for i in range(1, n):
        if np.isnan(resistance[i]) or np.isnan(support[i]):
            continue
        prev_c = close[i - 1]
        cross_down = (prev_c >= support[i]) and (close[i] < support[i])
        cross_up = (prev_c <= resistance[i]) and (close[i] > resistance[i])
        bear_wick = (open_[i] - close[i]) < (high[i] - open_[i])
        bull_wick = (open_[i] - low[i]) > (close[i] - open_[i])
        vol_ok = osc[i] > volume_thresh

        if cross_down:
            if not bear_wick and vol_ok:
                breaks.append(dict(index=i, type='break_down', price=high[i], label='B', color='red'))
            elif bear_wick:
                breaks.append(dict(index=i, type='bear_wick', price=high[i], label='Bear Wick', color='red'))
        if cross_up:
            if not bull_wick and vol_ok:
                breaks.append(dict(index=i, type='break_up', price=low[i], label='B', color='green'))
            elif bull_wick:
                breaks.append(dict(index=i, type='bull_wick', price=low[i], label='Bull Wick', color='green'))

    return {
        'resistance': resistance,
        'support': support,
        'breaks': pd.DataFrame(breaks) if breaks else pd.DataFrame(columns=['index', 'type', 'price', 'label', 'color']),
    }


def _constant_segments(arr):
    segments, i, n = [], 0, len(arr)
    while i < n:
        if np.isnan(arr[i]):
            i += 1
            continue
        val, start = arr[i], i
        while i < n:
            if not np.isnan(arr[i]):
                if arr[i] != val and i != start:
                    break
                val = arr[i]
            i += 1
        segments.append((start, i - 1, val))
    return segments

def get_support_levels(sr):
    return np.sort(
        np.unique(
            np.round(sr['support'][~np.isnan(sr['support'])], 1)
            )
        )


def _make_sr_overlay(data, sr):
    x = data['x'].values
    overlay = hv.Overlay([])
    for arr, color in [(sr['resistance'], 'red'), (sr['support'], '#233dee')]:
        for s, e, val in _constant_segments(arr):
            overlay *= hv.Curve([(x[s], val), (x[e], val)]).opts(
                color=color, line_width=2.5, alpha=0.85)
    if not sr['breaks'].empty:
        for _, b in sr['breaks'].iterrows():
            idx = b['index']
            if idx >= len(x):
                continue
            marker = 'v' if b['color'] == 'red' else '^'
            overlay *= hv.Points([(x[idx], b['price'])]).opts(
                marker=marker, size=10, color=b['color'], alpha=0.9)
            overlay *= hv.Text(x[idx], b['price'], b['label'], fontsize=7).opts(
                color='white' if b['label'] == 'B' else b['color'])
    return overlay


def _make_vwmap_overlay(data):
    data.index = data.time
    vwap_ = ta.vwap(data.high, data.low, data.close, data.volume).to_frame(name="VWAP")
    vwap_["x"] = data["x"]
    return vwap_.hvplot(x='x', y='VWAP',kind = 'line', line_dash = "dashed", color = 'orange')

# ── Data fetching (cached) ──────────────────────────────────────────────

@pn.cache
def _extract_data(ticker: str, interval: str):
    extractor = Ticker(ticker)
    data = (
        extractor.yahoo_api_price(range=MAX_PERIOD[interval], dataGranularity=interval)
        .rename(columns={"timestamp": "time"})
        .reset_index()
    )
    data['positive'] = ((data.close - data.open) > 0).astype(int)
    data['x'] = range(len(data))
    data['timestamp_ms'] = pd.to_datetime(data['time']).astype(int) * 10**3
    return data


def _compute_default_xlim(data, interval):
    """Return (x_min, x_max) so the default view shows the last 1/5 of the data."""
    x_max = data['x'].max()
    window_days = _WINDOW_DAYS[interval]
    times = pd.to_datetime(data['time'])
    cutoff = times.max() - pd.Timedelta(days=window_days)
    mask = times >= cutoff
    x_min = data.loc[mask, 'x'].min() if mask.any() else 0
    return int(x_min), int(x_max)


def _compute_ylim(data, x_min, x_max, col_lo='low', col_hi='high', margin=0.02):
    """Dynamic y-limits for the visible x-window."""
    visible = data[(data['x'] >= x_min) & (data['x'] <= x_max)]
    if visible.empty:
        return None, None
    lo = visible[col_lo].min()
    hi = visible[col_hi].max()
    pad = (hi - lo) * margin
    return lo - pad, hi + pad


# ── Plot builders ───────────────────────────────────────────────────────

def make_plots(ticker: str, interval: str):
    """Return a (candlestick, volume, macd) column layout with shared x-axis."""
    data = _extract_data(ticker, interval)
    timestamp_map = dict(zip(data['x'], data['timestamp_ms']))
    fmt_hook = _make_tick_formatter(timestamp_map)

    x_min, x_max = _compute_default_xlim(data, interval)

    # ── Candlestick ─────────────────────────────────────────────────
    data['x_start'] = data['x'] - 0.4
    data['x_end'] = data['x'] + 0.4

    sr = calculate_sr_luxalgo(data)
    sr_overlay = _make_sr_overlay(data, sr)
    vwap_overlay = _make_vwmap_overlay(data)

    y_lo, y_hi = _compute_ylim(data, x_min, x_max)

    candle = (
        hv.Segments(data, kdims=['x', 'low', 'x', 'high'])
        * hv.Rectangles(data, kdims=['x_start', 'open', 'x_end', 'close'], vdims=['positive'])
        * vwap_overlay
        * sr_overlay
    ).opts(
        hv.opts.Rectangles(
            color='positive', cmap=['red', 'green'], responsive=True,
            show_grid=True, line_width=0, height=550, xaxis=None,
            xlim=(x_min, x_max), ylim=(y_lo, y_hi),
        ),
        hv.opts.Segments(
            color='positive', cmap=['red', 'green'], responsive=True,
            hooks=[_hook_crosshair],
        ),
    )

    # ── Volume ──────────────────────────────────────────────────────
    v_lo, v_hi = _compute_ylim(data, x_min, x_max, 'volume', 'volume', margin=0.05)

    volume = data.hvplot(
        x='x', y='volume', kind='bar', responsive=True,
        color='positive', cmap=['red', 'green'], grid=True, line_width=0,
    ).opts(
        hooks=[_hook_crosshair], height=150, xaxis=None,
        xlim=(x_min, x_max), ylim=(0, v_hi),
    )

    # ── MACD ────────────────────────────────────────────────────────
    macd_ = ta.macd(data['close'])
    macd_['x'] = data['x'].values

    macd_visible = macd_[(macd_['x'] >= x_min) & (macd_['x'] <= x_max)]
    macd_cols = ['MACDh_12_26_9', 'MACD_12_26_9', 'MACDs_12_26_9']
    m_lo = macd_visible[macd_cols].min().min()
    m_hi = macd_visible[macd_cols].max().max()
    m_pad = (m_hi - m_lo) * 0.05
    macd_ylim = (m_lo - m_pad, m_hi + m_pad)

    bar = macd_.hvplot(
        x='x', y='MACDh_12_26_9', kind='bar', responsive=True,
        color='grey', grid=True, line_width=0,
    ).opts(
        hooks=[fmt_hook, _hook_crosshair], height=175,
        xlim=(x_min, x_max), ylim=macd_ylim,
    )
    ema12 = macd_.hvplot(x='x', y='MACD_12_26_9', kind='line', responsive=True, color='blue')
    ema26 = macd_.hvplot(x='x', y='MACDs_12_26_9', kind='line', responsive=True, color='yellow')

    macd_plot = bar * ema12 * ema26

    # ── Compose: shared x-axis, only bottom plot gets x labels ─────
    col = pn.Column(
        pn.pane.HoloViews(candle, sizing_mode='stretch_width'),
        pn.pane.HoloViews(volume, sizing_mode='stretch_width'),
        pn.pane.HoloViews(macd_plot, sizing_mode='stretch_width'),
        sizing_mode='stretch_width',
    )
    return col