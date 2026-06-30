"""
════════════════════════════════════════════════════════════════
 ESTRATEGIA: Opening Range Breakout (ORB) con filtro de tendencia
 PROGRAMA:   IEB — Programa Ejecutivo de Trading Cuantitativo
 ────────────────────────────────────────────────────────────────
 LÓGICA:
   1. Calcular el rango de los primeros 30 min de sesión (09:30–10:00)
   2. Entrar largo si el precio rompe el máximo del rango
      Entrar corto si el precio rompe el mínimo del rango
   3. Filtro de volumen: solo operar si volumen > 1.5× media 20 días
   4. Filtro de tendencia: solo largos si SPY > MA20 diaria
                           solo cortos si SPY < MA20 diaria
   5. Stop Loss: lado opuesto del rango
   6. Take Profit: 2× amplitud del rango (R:R = 1:2)
   7. Cierre forzado: 15:30 ET si no se tocó TP ni SL
 ────────────────────────────────────────────────────────────────
 SUPUESTOS (realistas para el tribunal):
   - Comisiones: $0.01 por acción por lado (=$0.02 round-trip)
   - Slippage:   0.05% del precio de entrada por lado
   - Fill:       al cierre de la vela de ruptura (no look-ahead)
   - Datos:      Alpaca IEX feed, ajustados por splits
════════════════════════════════════════════════════════════════
"""

import os
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates
from datetime import datetime
from dotenv import load_dotenv
import warnings
warnings.filterwarnings("ignore")

load_dotenv()   # lee variables desde el archivo .env en el directorio del script

# ─────────────────────────────────────────────
#  CONFIGURACIÓN
# ─────────────────────────────────────────────
API_KEY    = os.getenv("ALPACA_API_KEY")
API_SECRET = os.getenv("ALPACA_API_SECRET")
BASE_URL   = "https://data.alpaca.markets"

if not API_KEY or not API_SECRET:
    raise RuntimeError(
        "Faltan credenciales. Crea un archivo .env con:\n"
        "  ALPACA_API_KEY=tu_api_key\n"
        "  ALPACA_API_SECRET=tu_api_secret"
    )

SYMBOLS    = ["TSLA", "NVDA", "AAPL", "MSFT", "AMZN", "META", "SPY", "QQQ"]
START_DATE = "2020-01-01"
END_DATE   = datetime.today().strftime("%Y-%m-%d")

# Parámetros de la estrategia
ORB_CANDLES     = 1          # nº de velas 30min que forman el rango (1 = primera vela 09:30)
VOL_MULT        = 1.5        # filtro volumen: > X veces la media
VOL_MA_PERIOD   = 20         # media de volumen en días
TREND_MA        = 20         # MA diaria para filtro de tendencia (sobre SPY)
RR_RATIO        = 1.5        # Take Profit = RR × amplitud del rango
CLOSE_HOUR      = 15         # hora de cierre forzado (ET)
CLOSE_MIN       = 30
CAPITAL         = 100_000    # capital inicial
RISK_PCT        = 0.01       # riesgo por operación: 1% del capital
COMMISSION      = 0.01       # $ por acción por lado
SLIPPAGE_PCT    = 0.0005     # 0.05% slippage por lado

PALETTE = {
    "bg":       "#0D1117",
    "panel":    "#161B22",
    "accent":   "#58A6FF",
    "positive": "#3FB950",
    "negative": "#F85149",
    "neutral":  "#E3B341",
    "text":     "#E6EDF3",
    "subtext":  "#8B949E",
    "grid":     "#21262D",
}

# ─────────────────────────────────────────────
#  1. DESCARGA DE DATOS
# ─────────────────────────────────────────────

def fetch_bars(symbol, timeframe, start, end):
    url = f"{BASE_URL}/v2/stocks/{symbol}/bars"
    headers = {
        "APCA-API-KEY-ID":     API_KEY,
        "APCA-API-SECRET-KEY": API_SECRET,
    }
    params = {
        "timeframe":  timeframe,
        "start":      f"{start}T00:00:00Z",
        "end":        f"{end}T23:59:59Z",
        "limit":      10000,
        "adjustment": "split",
        "feed":       "iex",
    }
    all_bars, next_token = [], None
    while True:
        if next_token:
            params["page_token"] = next_token
        r = requests.get(url, headers=headers, params=params)
        if r.status_code != 200:
            raise RuntimeError(f"Alpaca {r.status_code} [{symbol}]: {r.text}")
        data = r.json()
        all_bars.extend(data.get("bars", []))
        next_token = data.get("next_page_token")
        if not next_token:
            break
    if not all_bars:
        raise ValueError(f"Sin datos: {symbol} {timeframe}")
    df = pd.DataFrame(all_bars)
    df["t"] = pd.to_datetime(df["t"]).dt.tz_convert("America/New_York").dt.tz_localize(None)
    df.set_index("t", inplace=True)
    df.rename(columns={"o":"open","h":"high","l":"low","c":"close","v":"volume"}, inplace=True)
    return df[["open","high","low","close","volume"]].sort_index()


# ─────────────────────────────────────────────
#  2. FILTRO DE TENDENCIA (SPY diario)
# ─────────────────────────────────────────────

def build_spy_trend_filter(df_spy_daily):
    """
    True  → mercado alcista → solo largos
    False → mercado bajista → solo cortos
    """
    ma   = df_spy_daily["close"].rolling(TREND_MA).mean()
    bull = (df_spy_daily["close"] > ma)
    bull.index = bull.index.normalize()
    return bull


# ─────────────────────────────────────────────
#  3. FILTRO DE VOLUMEN (media diaria)
# ─────────────────────────────────────────────

def build_volume_filter(df_30m):
    """
    Agrega volumen diario y calcula media móvil.
    Devuelve Serie indexada por fecha con el umbral de volumen mínimo.
    """
    daily_vol = df_30m["volume"].resample("D").sum()
    vol_ma    = daily_vol.rolling(VOL_MA_PERIOD).mean()
    threshold = vol_ma * VOL_MULT
    return threshold   # dict-like: fecha → umbral


# ─────────────────────────────────────────────
#  4. BACKTEST POR ACTIVO
# ─────────────────────────────────────────────

def run_backtest(symbol, df_30m, spy_trend, vol_threshold, capital_start):
    """
    Itera día a día:
      - Forma el rango con la primera vela 30min (09:30–10:00)
      - Busca ruptura en velas siguientes hasta cierre forzado
      - Aplica filtros de volumen y tendencia
      - Gestiona SL, TP y cierre forzado con comisiones y slippage
    """
    df = df_30m.copy()
    df["date"] = df.index.date
    trading_days = sorted(df["date"].unique())

    trades    = []
    equity    = capital_start
    equity_ts = []   # (fecha, equity)

    for day in trading_days:
        day_df = df[df["date"] == day].copy()
        equity_ts.append((pd.Timestamp(day), equity))

        # Necesitamos al menos 3 velas en el día
        if len(day_df) < 3:
            continue

        # ── Rango ORB ──────────────────────────────────
        # Primera vela: 09:30–10:00
        orb_candle = day_df.iloc[0]
        if day_df.index[0].hour != 9 or day_df.index[0].minute != 30:
            continue   # el día no empieza a la hora correcta

        orb_high  = orb_candle["high"]
        orb_low   = orb_candle["low"]
        orb_range = orb_high - orb_low

        if orb_range <= 0:
            continue

        # ── Filtro de volumen ───────────────────────────
        day_ts    = pd.Timestamp(day)
        day_vol   = day_df["volume"].sum()
        threshold = vol_threshold.get(day_ts, np.nan)
        if pd.isna(threshold) or day_vol < threshold:
            continue   # volumen insuficiente

        # ── Filtro de tendencia ─────────────────────────
        # Usamos el día anterior para evitar look-ahead
        prev_day   = day_ts - pd.Timedelta(days=1)
        # Buscar el dato más reciente disponible antes del día actual
        avail_days = [d for d in spy_trend.index if d <= prev_day]
        if not avail_days:
            continue
        is_bull    = spy_trend[max(avail_days)]

        # ── Buscar ruptura en velas siguientes ──────────
        remaining = day_df.iloc[1:]   # a partir de 10:00
        trade_done = False

        for ts, row in remaining.iterrows():
            # Cierre forzado
            if ts.hour > CLOSE_HOUR or (ts.hour == CLOSE_HOUR and ts.minute >= CLOSE_MIN):
                break

            direction = None
            if row["close"] > orb_high and is_bull:
                direction = "LONG"
            elif row["close"] < orb_low and not is_bull:
                direction = "SHORT"

            if direction is None:
                continue

            # ── Sizing por riesgo ───────────────────────
            if direction == "LONG":
                entry_px  = row["close"] * (1 + SLIPPAGE_PCT)
                stop_px   = orb_low
                tp_px     = entry_px + RR_RATIO * orb_range
            else:
                entry_px  = row["close"] * (1 - SLIPPAGE_PCT)
                stop_px   = orb_high
                tp_px     = entry_px - RR_RATIO * orb_range

            sl_dist   = abs(entry_px - stop_px)
            if sl_dist <= 0:
                break

            risk_amt  = equity * RISK_PCT
            shares    = int(risk_amt / sl_dist)
            if shares == 0:
                break

            cost = shares * entry_px
            if cost > equity:
                shares = int(equity / entry_px)
                if shares == 0:
                    break
                cost = shares * entry_px

            equity -= cost
            entry_ts = ts

            # ── Simular evolución hasta SL/TP/cierre ────
            exit_px     = None
            exit_reason = None
            future      = day_df[day_df.index > ts]

            for fts, frow in future.iterrows():
                force_close = (fts.hour > CLOSE_HOUR or
                               (fts.hour == CLOSE_HOUR and fts.minute >= CLOSE_MIN))

                if direction == "LONG":
                    if frow["low"] <= stop_px:
                        exit_px     = stop_px
                        exit_reason = "Stop Loss"
                        break
                    if frow["high"] >= tp_px:
                        exit_px     = tp_px
                        exit_reason = "Take Profit"
                        break
                else:
                    if frow["high"] >= stop_px:
                        exit_px     = stop_px
                        exit_reason = "Stop Loss"
                        break
                    if frow["low"] <= tp_px:
                        exit_px     = tp_px
                        exit_reason = "Take Profit"
                        break

                if force_close:
                    exit_px     = frow["close"] * (1 - SLIPPAGE_PCT if direction == "LONG" else 1 + SLIPPAGE_PCT)
                    exit_reason = "Cierre Forzado"
                    break

            if exit_px is None:
                # Cierre al último precio del día
                last = day_df.iloc[-1]
                exit_px     = last["close"]
                exit_reason = "Cierre Forzado"

            # ── Comisiones ──────────────────────────────
            commission_total = shares * COMMISSION * 2   # entrada + salida

            if direction == "LONG":
                gross_pnl = shares * (exit_px - entry_px)
            else:
                gross_pnl = shares * (entry_px - exit_px)

            net_pnl  = gross_pnl - commission_total
            ret_pct  = net_pnl / (shares * entry_px) * 100

            equity  += shares * entry_px + net_pnl   # devolver capital + PnL

            trades.append({
                "symbol":        symbol,
                "date":          day,
                "entry_ts":      entry_ts,
                "direction":     direction,
                "entry_price":   round(entry_px, 4),
                "exit_price":    round(exit_px, 4),
                "stop_price":    round(stop_px, 4),
                "tp_price":      round(tp_px, 4),
                "orb_range":     round(orb_range, 4),
                "shares":        shares,
                "gross_pnl":     round(gross_pnl, 2),
                "commission":    round(commission_total, 2),
                "net_pnl":       round(net_pnl, 2),
                "return_pct":    round(ret_pct, 4),
                "exit_reason":   exit_reason,
            })
            trade_done = True
            break   # un trade por día por activo

    equity_df = pd.DataFrame(equity_ts, columns=["date","equity"]).set_index("date")
    trades_df = pd.DataFrame(trades)
    return equity_df, trades_df


# ─────────────────────────────────────────────
#  5. MÉTRICAS
# ─────────────────────────────────────────────

def compute_metrics(equity_df, trades_df, capital_start, bh_close):
    eq      = equity_df["equity"].dropna()
    n_years = max((eq.index[-1] - eq.index[0]).days / 365, 0.01)

    final   = eq.iloc[-1]
    total_r = (final / capital_start - 1) * 100
    cagr    = ((final / capital_start) ** (1 / n_years) - 1) * 100

    # ── Volatilidad: sobre todos los días (para contexto general) ──
    daily_r_all = eq.pct_change().dropna()
    vol         = daily_r_all.std() * np.sqrt(252) * 100

    rf = 0.05

    # ── Sharpe y Sortino CORRECTOS para estrategia intradiaria ──────────
    # Metodología:
    #   1. Solo retornos de trades reales (excluye días sin posición)
    #   2. rf = 0 porque los trades duran horas, no compiten con inversión anual
    #   3. Factor de anualización = sqrt(trades_por_año), no sqrt(252)
    # Referencia: Pardo (2008) "The Evaluation and Optimization of Trading Strategies"
    if not trades_df.empty:
        trade_rets   = trades_df["return_pct"] / 100
        n_trades_yr  = len(trade_rets) / n_years
        # rf=0 para intradiario: el capital no está comprometido overnight
        sharpe   = (trade_rets.mean() / trade_rets.std() * np.sqrt(n_trades_yr)) if trade_rets.std() != 0 else 0
        down_t   = trade_rets[trade_rets < 0].std()
        sortino  = (trade_rets.mean() / down_t * np.sqrt(n_trades_yr)) if down_t != 0 else 0
    else:
        sharpe  = 0
        sortino = 0

    roll_mx = eq.cummax()
    mdd     = ((eq - roll_mx) / roll_mx).min() * 100
    calmar  = cagr / abs(mdd) if mdd != 0 else 0

    # Buy & Hold
    bh_r    = (bh_close.iloc[-1] / bh_close.iloc[0] - 1) * 100
    bh_cagr = ((bh_close.iloc[-1] / bh_close.iloc[0]) ** (1/n_years) - 1) * 100
    bh_dr   = bh_close.pct_change().dropna()
    bh_ex   = bh_dr - rf / 252
    bh_sh   = (bh_ex.mean() / bh_ex.std() * np.sqrt(252)) if bh_ex.std() != 0 else 0
    bh_eq   = capital_start * (1 + bh_dr).cumprod()
    bh_mdd  = ((bh_eq - bh_eq.cummax()) / bh_eq.cummax()).min() * 100

    if not trades_df.empty:
        n_t      = len(trades_df)
        wr       = (trades_df["net_pnl"] > 0).mean() * 100
        wins     = trades_df[trades_df["net_pnl"] > 0]["net_pnl"].sum()
        losses   = abs(trades_df[trades_df["net_pnl"] <= 0]["net_pnl"].sum())
        pf       = wins / losses if losses > 0 else np.inf
        avg_r    = trades_df["return_pct"].mean()
        best     = trades_df["return_pct"].max()
        worst    = trades_df["return_pct"].min()
        tot_pnl  = trades_df["net_pnl"].sum()
        tot_com  = trades_df["commission"].sum()
        exits    = trades_df["exit_reason"].value_counts().to_dict()
        pnl_by_exit = trades_df.groupby("exit_reason")["net_pnl"].sum().to_dict()
        wr_by_exit  = trades_df.groupby("exit_reason").apply(
            lambda x: (x["net_pnl"] > 0).mean() * 100).to_dict()
        avg_win  = trades_df[trades_df["net_pnl"] > 0]["return_pct"].mean() if wr > 0 else 0
        avg_loss = trades_df[trades_df["net_pnl"] <= 0]["return_pct"].mean() if wr < 100 else 0
        expect   = (wr/100 * avg_win) + ((1 - wr/100) * avg_loss)
        longs    = (trades_df["direction"] == "LONG").sum()
        shorts   = (trades_df["direction"] == "SHORT").sum()
    else:
        n_t = wr = pf = avg_r = best = worst = tot_pnl = tot_com = 0
        exits = {}; avg_win = avg_loss = expect = longs = shorts = 0
        pnl_by_exit = {}; wr_by_exit = {}

    return {
        "final": final, "total_ret": total_r, "cagr": cagr,
        "vol": vol, "sharpe": sharpe, "sortino": sortino,
        "mdd": mdd, "calmar": calmar,
        "bh_ret": bh_r, "bh_cagr": bh_cagr, "bh_sharpe": bh_sh, "bh_mdd": bh_mdd,
        "n_trades": n_t, "win_rate": wr, "profit_factor": pf,
        "avg_ret": avg_r, "best": best, "worst": worst,
        "total_pnl": tot_pnl, "total_commission": tot_com,
        "avg_win": avg_win, "avg_loss": avg_loss, "expectancy": expect,
        "longs": longs, "shorts": shorts, "exits": exits,
        "pnl_by_exit": pnl_by_exit, "wr_by_exit": wr_by_exit,
    }


# ─────────────────────────────────────────────
#  6. GRÁFICO POR ACTIVO
# ─────────────────────────────────────────────

def plot_symbol(symbol, equity_df, trades_df, df_30m, metrics, out_dir):
    fig = plt.figure(figsize=(20, 22), facecolor=PALETTE["bg"])
    fig.suptitle(
        f"{symbol}  |  Opening Range Breakout  |  {START_DATE} → {END_DATE}",
        fontsize=14, fontweight="bold", color=PALETTE["text"], y=0.99
    )
    gs = gridspec.GridSpec(4, 2, figure=fig, hspace=0.55, wspace=0.3,
                           height_ratios=[2, 1, 1, 1.2])

    # ── Equity vs BH ────────────────────────────
    ax1 = fig.add_subplot(gs[0, :])
    ax1.set_facecolor(PALETTE["panel"])
    ax1.plot(equity_df.index, equity_df["equity"],
             color=PALETTE["positive"], lw=2, label="ORB Strategy")

    # Buy & Hold normalizado
    daily_close = df_30m["close"].resample("D").last().dropna()
    bh_eq = CAPITAL * (daily_close / daily_close.iloc[0])
    ax1.plot(bh_eq.index, bh_eq, color=PALETTE["accent"],
             lw=1.5, alpha=0.7, label="Buy & Hold")
    ax1.axhline(CAPITAL, color=PALETTE["subtext"], lw=0.8, ls="--", alpha=0.4)
    ax1.set_title("Curva de capital — Estrategia ORB vs Buy & Hold",
                  color=PALETTE["text"], fontsize=11)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax1.legend(facecolor=PALETTE["panel"], labelcolor=PALETTE["text"], fontsize=10)
    _style_ax(ax1)

    # ── Distribución de retornos por trade ──────
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.set_facecolor(PALETTE["panel"])
    if not trades_df.empty:
        rets = trades_df["return_pct"]
        ax2.hist(rets[rets > 0], bins=20, color=PALETTE["positive"],
                 alpha=0.7, label="Ganadores")
        ax2.hist(rets[rets <= 0], bins=20, color=PALETTE["negative"],
                 alpha=0.7, label="Perdedores")
        ax2.axvline(rets.mean(), color=PALETTE["neutral"], lw=1.5,
                    ls="--", label=f"Media: {rets.mean():.2f}%")
    ax2.set_title("Distribución de retornos por trade (%)",
                  color=PALETTE["text"], fontsize=10)
    ax2.legend(facecolor=PALETTE["panel"], labelcolor=PALETTE["text"], fontsize=8)
    _style_ax_simple(ax2)

    # ── PnL acumulado por trade ──────────────────
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.set_facecolor(PALETTE["panel"])
    if not trades_df.empty:
        cum_pnl = trades_df["net_pnl"].cumsum()
        colors_bar = [PALETTE["positive"] if v > 0 else PALETTE["negative"]
                      for v in trades_df["net_pnl"]]
        ax3.bar(range(len(cum_pnl)), cum_pnl, color=PALETTE["accent"],
                alpha=0.7, width=1)
        ax3.axhline(0, color=PALETTE["subtext"], lw=0.7, ls="--")
    ax3.set_title("PnL acumulado por trade (neto, USD)", color=PALETTE["text"], fontsize=10)
    ax3.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    _style_ax_simple(ax3)

    # ── Drawdown ──────────────────────────────────
    ax4 = fig.add_subplot(gs[2, :])
    ax4.set_facecolor(PALETTE["panel"])
    eq  = equity_df["equity"]
    dd  = (eq - eq.cummax()) / eq.cummax() * 100
    ax4.fill_between(dd.index, dd, 0, color=PALETTE["negative"], alpha=0.6)
    ax4.set_title(f"Drawdown (%) — Máximo: {metrics['mdd']:.1f}%",
                  color=PALETTE["text"], fontsize=10)
    ax4.set_ylabel("%", color=PALETTE["subtext"])
    _style_ax(ax4)

    # ── Tabla de métricas ─────────────────────────
    ax5 = fig.add_subplot(gs[3, :])
    ax5.set_facecolor(PALETTE["panel"])
    ax5.axis("off")

    rows = [
        ("Retorno total",            f"{metrics['total_ret']:.1f}%",          f"{metrics['bh_ret']:.1f}%"),
        ("CAGR anual",               f"{metrics['cagr']:.1f}%",               f"{metrics['bh_cagr']:.1f}%"),
        ("Sharpe Ratio",             f"{metrics['sharpe']:.2f}",              f"{metrics['bh_sharpe']:.2f}"),
        ("Sortino Ratio",            f"{metrics['sortino']:.2f}",             "—"),
        ("Max Drawdown",             f"{metrics['mdd']:.1f}%",                f"{metrics['bh_mdd']:.1f}%"),
        ("Calmar Ratio",             f"{metrics['calmar']:.2f}",              "—"),
        ("Nº Trades",                f"{metrics['n_trades']} (L:{metrics['longs']} / S:{metrics['shorts']})", "—"),
        ("Win Rate",                 f"{metrics['win_rate']:.1f}%",           "—"),
        ("Profit Factor",            f"{metrics['profit_factor']:.2f}",       "—"),
        ("Expectancy (% / trade)",   f"{metrics['expectancy']:.3f}%",         "—"),
        ("Media ganadores",          f"{metrics['avg_win']:.2f}%",            "—"),
        ("Media perdedores",         f"{metrics['avg_loss']:.2f}%",           "—"),
        ("Mejor / Peor trade",       f"{metrics['best']:.2f}% / {metrics['worst']:.2f}%", "—"),
        ("PnL neto total",           f"${metrics['total_pnl']:,.0f}",         "—"),
        ("Comisiones totales",       f"${metrics['total_commission']:,.0f}",  "—"),
    ]

    table = ax5.table(
        cellText=rows,
        colLabels=["Métrica", "ORB Strategy", "Buy & Hold"],
        cellLoc="center", loc="center", bbox=[0, 0, 1, 1],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (r, c), cell in table.get_celld().items():
        cell.set_facecolor(PALETTE["panel"] if r > 0 else PALETTE["bg"])
        cell.set_edgecolor(PALETTE["grid"])
        cell.set_text_props(color=PALETTE["text"] if r > 0 else PALETTE["accent"])
    ax5.set_title("Métricas de resultados (con comisiones y slippage)",
                  color=PALETTE["text"], fontsize=10, pad=8)

    out = os.path.join(out_dir, f"ORB_{symbol}.png")
    plt.savefig(out, dpi=130, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"   📊 {out}")


# ─────────────────────────────────────────────
#  7. GRÁFICO RESUMEN MULTI-ACTIVO
# ─────────────────────────────────────────────

def plot_summary(all_metrics, out_dir):
    symbols = list(all_metrics.keys())
    fig, axes = plt.subplots(2, 3, figsize=(20, 10), facecolor=PALETTE["bg"])
    fig.suptitle("Resumen ORB — todos los activos (con comisiones y slippage)",
                 fontsize=14, fontweight="bold", color=PALETTE["text"])

    plots = [
        ("total_ret",     "Retorno Total (%)",   PALETTE["accent"]),
        ("cagr",          "CAGR (%)",            PALETTE["positive"]),
        ("sharpe",        "Sharpe Ratio",        PALETTE["neutral"]),
        ("mdd",           "Max Drawdown (%)",    PALETTE["negative"]),
        ("win_rate",      "Win Rate (%)",        PALETTE["accent"]),
        ("expectancy",    "Expectancy (% / trade)", PALETTE["positive"]),
    ]

    for ax, (key, label, color) in zip(axes.flat, plots):
        values = [all_metrics[s].get(key, 0) for s in symbols]
        bar_colors = [PALETTE["positive"] if v >= 0 else PALETTE["negative"]
                      for v in values]
        if key == "mdd":
            bar_colors = [PALETTE["negative"] if v < -15 else PALETTE["neutral"]
                          for v in values]
        bars = ax.bar(symbols, values, color=bar_colors, alpha=0.85,
                      edgecolor=PALETTE["grid"], linewidth=0.8)
        ax.set_facecolor(PALETTE["panel"])
        ax.set_title(label, color=PALETTE["text"], fontsize=11, fontweight="bold")
        ax.tick_params(colors=PALETTE["text"], labelsize=8)
        ax.axhline(0, color=PALETTE["subtext"], lw=0.7, ls="--", alpha=0.5)
        for spine in ax.spines.values():
            spine.set_edgecolor(PALETTE["grid"])
        ax.grid(axis="y", color=PALETTE["grid"], lw=0.5, alpha=0.5)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + (max(abs(v) for v in values) * 0.02),
                    f"{val:.1f}", ha="center", va="bottom",
                    color=PALETTE["text"], fontsize=8, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(out_dir, "ORB_RESUMEN.png")
    plt.savefig(out, dpi=130, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"   📊 Resumen: {out}")


def plot_equity_all(all_equity, all_metrics, out_dir):
    fig, ax = plt.subplots(figsize=(18, 8), facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["panel"])
    colors = ["#3FB950","#58A6FF","#E3B341","#F85149","#A371F7","#F78166","#79C0FF","#56D364"]
    for (sym, eq_df), color in zip(all_equity.items(), colors):
        ret = all_metrics[sym]["total_ret"]
        ax.plot(eq_df.index, eq_df["equity"], lw=1.8, color=color,
                label=f"{sym} ({ret:+.1f}%)")
    ax.axhline(CAPITAL, color=PALETTE["subtext"], lw=0.8, ls="--", alpha=0.5, label="Capital inicial")
    ax.set_title("Curvas de capital — ORB Strategy (todos los activos)",
                 color=PALETTE["text"], fontsize=13, fontweight="bold")
    ax.set_ylabel("Capital (USD)", color=PALETTE["subtext"])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax.legend(facecolor=PALETTE["panel"], labelcolor=PALETTE["text"],
              fontsize=10, loc="upper left")
    ax.tick_params(colors=PALETTE["subtext"])
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")
    for spine in ax.spines.values():
        spine.set_edgecolor(PALETTE["grid"])
    ax.grid(color=PALETTE["grid"], lw=0.5, alpha=0.5)
    plt.tight_layout()
    out = os.path.join(out_dir, "ORB_EQUITY_TODAS.png")
    plt.savefig(out, dpi=130, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"   📊 Equity combinada: {out}")


def _style_ax(ax):
    ax.tick_params(colors=PALETTE["subtext"], labelsize=7)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")
    for spine in ax.spines.values():
        spine.set_edgecolor(PALETTE["grid"])
    ax.grid(axis="y", color=PALETTE["grid"], lw=0.5, alpha=0.6)


def _style_ax_simple(ax):
    ax.tick_params(colors=PALETTE["subtext"], labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor(PALETTE["grid"])
    ax.grid(axis="y", color=PALETTE["grid"], lw=0.5, alpha=0.6)


# ─────────────────────────────────────────────
#  8. CONSOLA RESUMEN
# ─────────────────────────────────────────────

def print_summary(all_metrics):
    sep = "═" * 80
    print(f"\n{sep}")
    print(f"  ORB — Opening Range Breakout | {START_DATE} → {END_DATE}")
    print(f"  Rango: primeros 30 min | TP: {RR_RATIO}×rango | Filtro vol: {VOL_MULT}× | Filtro SPY MA{TREND_MA}")
    print(f"  Comisiones: $0.01/acción/lado | Slippage: {SLIPPAGE_PCT*100:.2f}% por lado")
    print(sep)
    hdr = f"{'Sym':<6} {'Ret%':>7} {'CAGR%':>7} {'Sharpe':>7} {'Calmar':>7} {'MDD%':>7} {'WR%':>6} {'PF':>5} {'Expect':>8} {'Trades':>7} {'BH%':>7}"
    print(f"\n  {hdr}")
    print(f"  {'─'*84}")
    for sym, m in all_metrics.items():
        beat = "✅" if m["total_ret"] > m["bh_ret"] else "❌"
        print(
            f"  {sym:<6} "
            f"{m['total_ret']:>6.1f}% "
            f"{m['cagr']:>6.1f}% "
            f"{m['sharpe']:>7.2f} "
            f"{m['calmar']:>7.2f} "
            f"{m['mdd']:>6.1f}% "
            f"{m['win_rate']:>5.1f}% "
            f"{m['profit_factor']:>5.2f} "
            f"{m['expectancy']:>7.3f}% "
            f"{m['n_trades']:>7} "
            f"  {beat}{m['bh_ret']:>6.1f}%"
        )
    print(f"\n  {'─'*76}")
    print("  SALIDAS Y PnL NETO POR TIPO:")
    print(f"  {'─'*76}")
    print(f"  {'Sym':<6} {'Tipo salida':<24} {'N':>4} {'WR%':>6} {'PnL neto':>11} {'Media/trade':>12}")
    print(f"  {'─'*76}")
    for sym, m in all_metrics.items():
        exits    = m.get("exits", {})
        pnl_by   = m.get("pnl_by_exit", {})
        wr_by    = m.get("wr_by_exit", {})
        first    = True
        for reason, count in sorted(exits.items(), key=lambda x: -x[1]):
            pnl  = pnl_by.get(reason, 0)
            wr_r = wr_by.get(reason, 0)
            avg  = pnl / count if count > 0 else 0
            sign = "+" if pnl >= 0 else "-"
            tag  = sym if first else "      "
            print(f"  {tag:<6} {reason:<24} {count:>4} {wr_r:>5.1f}%  {sign}${abs(pnl):>9,.0f}  {sign}${abs(avg):>9,.1f}")
            first = False
        print()
    print(f"{sep}\n")


# ─────────────────────────────────────────────
#  9. MAIN
# ─────────────────────────────────────────────

def main():
    out_dir = os.path.expanduser("~/Downloads")
    print("🚀 Opening Range Breakout — Backtest IEB PETC")
    print(f"   Activos:     {', '.join(SYMBOLS)}")
    print(f"   Período:     {START_DATE} → {END_DATE}")
    print(f"   R:R mínimo:  1:{RR_RATIO}  |  Riesgo/trade: {RISK_PCT*100:.0f}%")
    print(f"   Comisiones:  $0.01/acción  |  Slippage: {SLIPPAGE_PCT*100:.2f}%\n")

    # Descargar SPY diario para filtro de tendencia
    print("⬇  Descargando SPY diario para filtro de tendencia...")
    df_spy_daily = fetch_bars("SPY", "1Day", START_DATE, END_DATE)
    spy_trend    = build_spy_trend_filter(df_spy_daily)
    print(f"   ✓ ({len(df_spy_daily)} días)\n")

    all_metrics, all_equity, all_trades = {}, {}, []

    for symbol in SYMBOLS:
        print(f"▶  {symbol}")
        try:
            print(f"   ⬇  Descargando 30min...", end=" ", flush=True)
            df_30m = fetch_bars(symbol, "30Min", START_DATE, END_DATE)
            print(f"✓ ({len(df_30m):,} velas)")

            vol_threshold = build_volume_filter(df_30m)

            print(f"   ⚙  Ejecutando backtest...")
            equity_df, trades_df = run_backtest(
                symbol, df_30m, spy_trend, vol_threshold, CAPITAL)

            daily_close  = df_30m["close"].resample("D").last().dropna()
            metrics      = compute_metrics(equity_df, trades_df, CAPITAL, daily_close)
            all_metrics[symbol] = metrics
            all_equity[symbol]  = equity_df
            if not trades_df.empty:
                all_trades.append(trades_df)

            plot_symbol(symbol, equity_df, trades_df, df_30m, metrics, out_dir)

        except Exception as e:
            print(f"   ❌ Error: {e}")
        print()

    if all_metrics:
        print_summary(all_metrics)
        plot_summary(all_metrics, out_dir)
        plot_equity_all(all_equity, all_metrics, out_dir)

        if all_trades:
            all_t    = pd.concat(all_trades, ignore_index=True)
            csv_path = os.path.join(out_dir, "ORB_trades.csv")
            all_t.to_csv(csv_path, index=False)
            print(f"   📄 Trades CSV: {csv_path}")


if __name__ == "__main__":
    main()
