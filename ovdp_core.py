"""Core logic for the OVDP calculator.
"""

from __future__ import annotations

import io
import os
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
from scipy.optimize import brentq


REQUIRED_COLUMNS = ['isin', 'series', 'currency', 'nominal', 'price',
                    'coupon_rate', 'coupon_freq', 'maturity_date']

SAMPLE_SEARCH_PATHS = [
    'ovdp_data.csv', 'ovdp_data.xlsx',
    'data/ovdp_data.csv', 'data/ovdp_data.xlsx',
]

DEFAULT_NOMINAL = 1000.0
DEFAULT_COUPON_FREQ = 2  # OVDP standard: semi-annual coupons


def _imply_coupon_rate(price: float, nominal: float, ytm: float,
                       years: float, freq: int) -> float:
    """Back-calculate annual coupon rate so that the given (price, ytm) are consistent.

    Rearranges P = c·F/m · A_n + F · v^n, where v = 1/(1+y/m) and A_n is the
    annuity factor, to solve for the annual coupon rate c.  Used to convert
    market-data schemas that publish (price, yield) into the calculator's
    (price, coupon_rate) representation.
    """
    if years <= 0 or nominal <= 0 or price <= 0:
        return 0.0
    n = max(round(years * freq), 1)
    y_per = ytm / freq
    if abs(y_per) < 1e-12:
        c_per = (price - nominal) / n
    else:
        v = 1.0 / (1.0 + y_per)
        annuity = (1.0 - v ** n) / y_per
        c_per = (price - nominal * v ** n) / annuity
    return max(c_per * freq / nominal, 0.0)


def _normalize_market_csv(df: pd.DataFrame) -> pd.DataFrame:
    """Map an external market-data CSV (price + yield_percent) onto the canonical schema.

    Expected input columns: isin, currency, maturity_date, price, yield_percent
    (plus optional bond_type, horizon_label).  Coupon rate is implied so that
    the calculator's YTM, when recomputed, reproduces the published yield.
    """
    df = df.copy()
    df['maturity_date'] = pd.to_datetime(df['maturity_date'])
    today = pd.Timestamp.today().normalize()
    years = ((df['maturity_date'] - today).dt.days / 365.25).clip(lower=0.01)

    df['nominal'] = DEFAULT_NOMINAL
    df['coupon_freq'] = DEFAULT_COUPON_FREQ
    ytm = pd.to_numeric(df['yield_percent'], errors='coerce') / 100.0

    df['coupon_rate'] = [
        _imply_coupon_rate(p, n, y, t, f) if pd.notna(y) else float('nan')
        for p, n, y, t, f in zip(df['price'], df['nominal'], ytm, years, df['coupon_freq'])
    ]
    df['series'] = df.get('bond_type', '').astype(str).str.strip() + ' ' + df['isin'].astype(str)
    df['series'] = df['series'].str.strip()
    df['issue_date'] = pd.NaT
    return df


def generate_sample_ovdp() -> pd.DataFrame:
    """Synthetic OVDP universe for offline runs and demos."""
    today = datetime.today()

    def _row(isin, series, ccy, price, coupon, days_left, days_old):
        return {
            'isin': isin, 'series': series, 'currency': ccy,
            'nominal': 1000, 'price': price, 'coupon_rate': coupon,
            'coupon_freq': 2,
            'maturity_date': today + timedelta(days=days_left),
            'issue_date': today - timedelta(days=days_old),
        }

    data = [
        _row('UA4000221604', 'UA2210-A',  'UAH', 985.00, 0.155,  182, 180),
        _row('UA4000221612', 'UA2211-B',  'UAH', 978.00, 0.160,  365, 365),
        _row('UA4000221620', 'UA2212-C',  'UAH', 965.00, 0.165,  548, 180),
        _row('UA4000221638', 'UA2213-D',  'UAH', 952.00, 0.175,  730, 365),
        _row('UA4000221646', 'UA2214-E',  'UAH', 945.00, 0.180, 1095, 270),
        _row('UA4000221653', 'UA2215-F',  'UAH', 935.00, 0.185, 1460, 180),
        _row('UA4000221661', 'UA2216-G',  'UAH', 920.00, 0.190, 1825,  90),
        _row('UA4000221679', 'UA2217-H',  'UAH', 910.00, 0.195, 2190,  60),
        _row('UA4000221687', 'UA2218-I',  'UAH', 900.00, 0.200, 2555,  30),
        _row('UA4000225001', 'UA-USD-01', 'USD', 992.00, 0.050,  548, 180),
        _row('UA4000225002', 'UA-USD-02', 'USD', 985.00, 0.055, 1095,  90),
        _row('UA4000225003', 'UA-USD-03', 'USD', 978.00, 0.060, 1825,  60),
        _row('UA4000226001', 'UA-EUR-01', 'EUR', 995.00, 0.040,  730, 120),
        # Edge case row — exercised by clean_ovdp_data
        {'isin': 'UA4000229999', 'series': 'UA-INCOMPLETE', 'currency': 'UAH',
         'nominal': 1000, 'price': None, 'coupon_rate': None, 'coupon_freq': 2,
         'maturity_date': today + timedelta(days=365),
         'issue_date': today - timedelta(days=30)},
    ]
    return pd.DataFrame(data)


def load_ovdp_data(extra_paths: Optional[list[str]] = None) -> tuple[pd.DataFrame, str]:
    """Load OVDP universe from CSV/Excel, falling back to a built-in sample.

    Two CSV schemas are supported:
      * Canonical: isin, series, currency, nominal, price, coupon_rate,
        coupon_freq, maturity_date, issue_date.
      * External market data: isin, [bond_type], currency, maturity_date,
        [horizon_label], price, yield_percent — automatically normalized
        (coupon_rate is back-calculated from price + yield_percent).
    """
    paths = list(SAMPLE_SEARCH_PATHS)
    if extra_paths:
        paths = list(extra_paths) + paths

    for path in paths:
        if not os.path.exists(path):
            continue
        try:
            df = pd.read_csv(path) if path.endswith('.csv') else pd.read_excel(path)
            if 'yield_percent' in df.columns:
                df = _normalize_market_csv(df)
            else:
                df['maturity_date'] = pd.to_datetime(df['maturity_date'])
                if 'issue_date' in df.columns:
                    df['issue_date'] = pd.to_datetime(df['issue_date'])
            return df, f'file:{path}'
        except Exception:
            continue

    return generate_sample_ovdp(), 'builtin'


def validate_inputs(budget: float, horizon: float, currency: str,
                    min_ytm: float, max_share: float) -> tuple[list[str], list[str]]:
    """Return (errors, warnings). Errors stop the pipeline; warnings are advisory."""
    errors, warns = [], []

    if budget <= 0:
        errors.append('Бюджет має бути більший за 0.')
    elif budget < 1000:
        warns.append(f'Бюджет {budget:.0f} грн дуже малий — може не вистачити на жодну ОВДП.')

    if horizon <= 0:
        errors.append('Горизонт має бути більший за 0.')
    elif horizon < 0.5:
        warns.append('Горизонт менше 6 місяців — мало ОВДП підійдуть.')
    elif horizon > 15:
        warns.append('Горизонт більше 15 років — нетипово для ринку ОВДП.')

    if currency not in ('UAH', 'USD', 'EUR'):
        errors.append(f"Невідома валюта: '{currency}'. Допустимі: UAH, USD, EUR.")

    if min_ytm < 0:
        warns.append("Від'ємна мінімальна дохідність — нетипово.")

    if max_share <= 0 or max_share > 1:
        errors.append('Максимальна частка випуску має бути в діапазоні (0, 1].')

    return errors, warns


def clean_ovdp_data(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Drop incomplete rows, normalize types, derive maturity columns."""
    log: list[str] = []
    initial = len(df)
    df = df.copy()

    for col in ['price', 'coupon_rate', 'nominal', 'maturity_date']:
        if col in df.columns and df[col].isna().any():
            mask = df[col].isna()
            names = df.loc[mask, 'series'].tolist() if 'series' in df.columns else [f'{mask.sum()} рядків']
            log.append(f"Видалено через відсутність '{col}': {names}")
            df = df[~mask]

    df['maturity_date'] = pd.to_datetime(df['maturity_date'])
    if 'issue_date' in df.columns:
        df['issue_date'] = pd.to_datetime(df['issue_date'])

    today = pd.Timestamp.today()
    df['days_to_maturity'] = (df['maturity_date'] - today).dt.days
    df['years_to_maturity'] = df['days_to_maturity'] / 365.25

    expired = df['days_to_maturity'] <= 0
    if expired.any():
        log.append(f'Видалено {int(expired.sum())} вже погашених ОВДП.')
        df = df[~expired]

    df = df.reset_index(drop=True)
    log.append(f'Після очищення залишилося {len(df)} з {initial} ОВДП.')
    return df, log


def filter_ovdp(df: pd.DataFrame, currency: str, horizon_years: float,
                tolerance: Optional[float] = None) -> tuple[pd.DataFrame, list[str]]:
    """Filter by currency, then by horizon ± tolerance years.

    If tolerance is None, it adapts to the horizon: max(1.0, horizon * 0.4).
    If no bond fits the window, the 3 nearest by maturity are returned instead.
    """
    log: list[str] = []
    if tolerance is None:
        tolerance = max(1.0, horizon_years * 0.4)

    if currency in df['currency'].values:
        sub = df[df['currency'] == currency].copy()
        log.append(f'Фільтр валюти ({currency}): {len(sub)} ОВДП.')
    else:
        sub = df.copy()
        log.append(f'У даних немає {currency}; показуємо всі валюти.')

    window = sub[
        (sub['years_to_maturity'] >= horizon_years - tolerance) &
        (sub['years_to_maturity'] <= horizon_years + tolerance)
    ]

    if len(window) == 0:
        sub = sub.copy()
        sub['horizon_diff'] = (sub['years_to_maturity'] - horizon_years).abs()
        window = sub.nsmallest(3, 'horizon_diff').drop(columns=['horizon_diff'])
        log.append(f'У вікні {horizon_years}±{tolerance:.1f} років нічого; пропонуємо 3 найближчі.')
    else:
        log.append(f'У вікні {horizon_years}±{tolerance:.1f} років: {len(window)} ОВДП.')

    return window.reset_index(drop=True), log


def calculate_ytm(price: float, nominal: float, coupon_rate: float,
                  years_to_maturity: float, coupon_freq: int = 2) -> float:
    """Yield to Maturity. Solves P = Σ C/(1+y/m)^t + F/(1+y/m)^n for y.

    Periods use round(...) so 4.99 years gives 10 semi-annual periods, not 9.
    """
    if price <= 0 or nominal <= 0 or years_to_maturity <= 0:
        return float('nan')

    coupon = nominal * coupon_rate / coupon_freq
    n_periods = max(round(years_to_maturity * coupon_freq), 1)

    def residual(y: float) -> float:
        if y == 0:
            return coupon * n_periods + nominal - price
        y_per = y / coupon_freq
        pv_coupons = coupon * (1 - (1 + y_per) ** (-n_periods)) / y_per
        pv_face = nominal / (1 + y_per) ** n_periods
        return pv_coupons + pv_face - price

    try:
        return brentq(residual, -0.5, 5.0, xtol=1e-8)
    except (ValueError, RuntimeError):
        return float('nan')


def calculate_bond_metrics(row: pd.Series, budget: float, max_share: float) -> Optional[dict]:
    """Per-bond economics under a single-issue allocation.

    Quantity is bounded by both the budget and the per-issue share cap.
    Returns total *and* annualized ROI (CAGR) so a 127% total return on a
    6-year bond is not confused with an annual yield.
    """
    price = row['price']
    nominal = row['nominal']
    coupon_rate = row['coupon_rate']
    years = row['years_to_maturity']
    freq = int(row.get('coupon_freq', 2))

    max_by_budget = int(budget // price)
    max_by_share = int((budget * max_share) // price)
    quantity = min(max_by_budget, max_by_share)

    if quantity <= 0:
        return None

    total_cost = quantity * price
    coupon_per_period = nominal * coupon_rate / freq
    n_periods = max(round(years * freq), 1)
    total_coupons = quantity * coupon_per_period * n_periods
    total_nominal = quantity * nominal
    total_cashflow = total_coupons + total_nominal
    profit = total_cashflow - total_cost

    roi_total = profit / total_cost if total_cost > 0 else 0.0
    if years > 0 and total_cost > 0:
        roi_annual = (total_cashflow / total_cost) ** (1.0 / years) - 1.0
    else:
        roi_annual = 0.0

    return {
        'quantity': quantity,
        'total_cost': total_cost,
        'total_coupons': total_coupons,
        'total_nominal': total_nominal,
        'total_cashflow': total_cashflow,
        'profit': profit,
        'roi_total': roi_total * 100,
        'roi_annual': roi_annual * 100,
    }


def calculate_npv(price: float, nominal: float, coupon_rate: float,
                  years: float, freq: int, quantity: int,
                  discount_rate: float) -> float:
    """NPV of a single OVDP position at the given discount rate."""
    coupon = nominal * coupon_rate / freq
    n_periods = max(round(years * freq), 1)
    r_per = discount_rate / freq

    pv = 0.0
    for t in range(1, n_periods + 1):
        cf = coupon + (nominal if t == n_periods else 0.0)
        pv += cf / (1 + r_per) ** t

    return (pv - price) * quantity


def portfolio_metrics(scenario: dict, market: pd.DataFrame,
                      discount_rate: float = 0.0) -> dict:
    """Aggregate metrics for an entire portfolio (all positions in a scenario).

    Implements the full portfolio-level formulas from the spec:
        NPV_portfolio = Σ q_i · (Σ_t CF_{i,t}/(1+r/m)^t  −  P_i)
        ROI_total     = (Σ q_i · CF_total_i  −  Σ q_i · P_i) / Σ q_i · P_i
        ROI_annual    = (Σ CF_total / Σ Cost)^(1/T̄) − 1   (CAGR)
    where T̄ is the cost-weighted average years to maturity.
    Weighted YTM is also reported as the cost-weighted average YTM of holdings.
    """
    if not scenario or not scenario.get('positions'):
        return {}

    by_series = {row['series']: row for _, row in market.iterrows()}

    total_cost = 0.0
    total_inflow = 0.0
    total_npv = 0.0
    sum_years_x_cost = 0.0
    sum_ytm_x_cost = 0.0

    for pos in scenario['positions']:
        src = by_series.get(pos['series'])
        if src is None:
            continue
        q = pos['quantity']
        F = src['nominal']
        c = src['coupon_rate']
        T = src['years_to_maturity']
        m = int(src.get('coupon_freq', 2))
        n = max(round(T * m), 1)
        coupon = F * c / m

        cost_pos = q * pos['price']
        inflow_pos = q * (coupon * n + F)
        npv_pos = calculate_npv(pos['price'], F, c, T, m, q, discount_rate)

        total_cost += cost_pos
        total_inflow += inflow_pos
        total_npv += npv_pos
        sum_years_x_cost += T * cost_pos
        sum_ytm_x_cost += pos['ytm'] * cost_pos

    if total_cost <= 0:
        return {}

    weighted_years = sum_years_x_cost / total_cost
    weighted_ytm = sum_ytm_x_cost / total_cost
    profit = total_inflow - total_cost
    roi_total = profit / total_cost
    roi_annual = (total_inflow / total_cost) ** (1.0 / weighted_years) - 1.0 if weighted_years > 0 else 0.0

    return {
        'total_invested': total_cost,
        'total_inflow': total_inflow,
        'profit': profit,
        'npv': total_npv,
        'roi_total': roi_total,
        'roi_annual': roi_annual,
        'weighted_ytm': weighted_ytm,
        'weighted_years': weighted_years,
        'discount_rate': discount_rate,
    }


def compute_scores(df: pd.DataFrame, budget: float, horizon_years: float,
                   max_share: float,
                   weights: tuple[float, float, float] = (0.5, 0.3, 0.2)) -> pd.DataFrame:
    """Append ytm_norm, horizon_fit, budget_usage, score columns.

    Score = w_y · YTM_norm + w_h · HorizonFit + w_b · BudgetUsage,
    with default weights (0.5, 0.3, 0.2) per the spec.
    """
    sc = df.copy()

    if len(sc) == 0:
        for col in ['ytm_norm', 'horizon_fit', 'budget_usage', 'score']:
            sc[col] = []
        return sc

    ytm_min, ytm_max = sc['ytm'].min(), sc['ytm'].max()
    if ytm_max > ytm_min:
        sc['ytm_norm'] = (sc['ytm'] - ytm_min) / (ytm_max - ytm_min)
    else:
        sc['ytm_norm'] = 1.0

    sc['horizon_fit'] = (1 - (sc['years_to_maturity'] - horizon_years).abs()
                         / max(horizon_years, 1)).clip(0, 1)

    def _usage(price: float) -> float:
        max_qty = min(int(budget // price), int(budget * max_share // price))
        return max_qty * price / budget if max_qty > 0 else 0.0

    sc['budget_usage'] = sc['price'].apply(_usage)

    w_y, w_h, w_b = weights
    sc['score'] = w_y * sc['ytm_norm'] + w_h * sc['horizon_fit'] + w_b * sc['budget_usage']
    return sc


def _qty(price: float, budget: float, remaining: float, max_share: float) -> int:
    """Max integer units we can buy under both the share cap and remaining cash."""
    if price <= 0:
        return 0
    return min(int(remaining // price), int(budget * max_share // price))


def optimize_max_yield(scored: pd.DataFrame, budget: float, max_share: float) -> Optional[dict]:
    """Single-bond solver: pick the issue with highest YTM, fill up to max_share."""
    if len(scored) == 0:
        return None
    row = scored.loc[scored['ytm'].idxmax()]
    q = _qty(row['price'], budget, budget, max_share)
    if q <= 0:
        return None
    cost = q * row['price']
    return {
        'mode': 'max_yield',
        'positions': [{
            'series': row['series'], 'isin': row.get('isin', ''),
            'price': row['price'], 'quantity': q, 'cost': cost,
            'ytm': row['ytm'], 'years': row['years_to_maturity'],
        }],
        'total_cost': cost, 'remaining': budget - cost,
        'weighted_ytm': row['ytm'],
    }


def optimize_min_remainder(scored: pd.DataFrame, budget: float, max_share: float) -> Optional[dict]:
    """Multi-bond greedy solver maximising budget usage.

    A naive single-bond min_remainder is wrong: with max_share=0.30 it can
    never use more than 30% of the budget by definition. We instead fill the
    share cap on each issue (cheapest first), then top up with any leftover.
    """
    if len(scored) == 0:
        return None

    df = scored.sort_values('price').reset_index(drop=True)
    bought: dict[str, dict] = {}
    remaining = budget

    for _, row in df.iterrows():
        q = _qty(row['price'], budget, remaining, max_share)
        if q <= 0:
            continue
        cost = q * row['price']
        bought[row['series']] = {
            'series': row['series'], 'isin': row.get('isin', ''),
            'price': row['price'], 'quantity': q, 'cost': cost,
            'ytm': row['ytm'], 'years': row['years_to_maturity'],
        }
        remaining -= cost

    changed = True
    while changed and remaining > 0:
        changed = False
        for _, row in df.iterrows():
            current = bought.get(row['series'])
            current_qty = current['quantity'] if current else 0
            cap = int(budget * max_share // row['price'])
            if current_qty < cap and remaining >= row['price']:
                if current:
                    current['quantity'] += 1
                    current['cost'] += row['price']
                else:
                    bought[row['series']] = {
                        'series': row['series'], 'isin': row.get('isin', ''),
                        'price': row['price'], 'quantity': 1, 'cost': row['price'],
                        'ytm': row['ytm'], 'years': row['years_to_maturity'],
                    }
                remaining -= row['price']
                changed = True
                break

    positions = list(bought.values())
    if not positions:
        return None
    total_cost = sum(p['cost'] for p in positions)
    weighted_ytm = sum(p['ytm'] * p['cost'] for p in positions) / total_cost
    return {
        'mode': 'min_remainder',
        'positions': positions,
        'total_cost': total_cost,
        'remaining': budget - total_cost,
        'weighted_ytm': weighted_ytm,
    }


def optimize_balanced(scored: pd.DataFrame, budget: float, max_share: float) -> Optional[dict]:
    """Multi-bond greedy solver by score (the scoring model from the spec)."""
    if len(scored) == 0:
        return None

    df = scored.sort_values('score', ascending=False).reset_index(drop=True)
    positions = []
    remaining = budget

    for _, row in df.iterrows():
        q = _qty(row['price'], budget, remaining, max_share)
        if q <= 0:
            continue
        cost = q * row['price']
        positions.append({
            'series': row['series'], 'isin': row.get('isin', ''),
            'price': row['price'], 'quantity': q, 'cost': cost,
            'ytm': row['ytm'], 'years': row['years_to_maturity'],
            'score': row['score'],
        })
        remaining -= cost

    if not positions:
        return None
    total_cost = sum(p['cost'] for p in positions)
    weighted_ytm = sum(p['ytm'] * p['cost'] for p in positions) / total_cost
    return {
        'mode': 'balanced',
        'positions': positions,
        'total_cost': total_cost,
        'remaining': budget - total_cost,
        'weighted_ytm': weighted_ytm,
    }


def optimize_all(scored: pd.DataFrame, budget: float,
                 max_share: float) -> dict[str, Optional[dict]]:
    """Run all three optimizers and return a dict keyed by mode."""
    return {
        'max_yield': optimize_max_yield(scored, budget, max_share),
        'min_remainder': optimize_min_remainder(scored, budget, max_share),
        'balanced': optimize_balanced(scored, budget, max_share),
    }


def sensitivity_budget(scored: pd.DataFrame, base_budget: float,
                       horizon_years: float, max_share: float,
                       sweep: tuple[float, ...] = (0.5, 0.75, 1.0, 1.25, 1.5),
                       mode: str = 'balanced') -> pd.DataFrame:
    """Sweep budget ± 50% and report blended YTM and budget usage at each point."""
    rows = []
    optimizer = {
        'balanced': optimize_balanced,
        'max_yield': optimize_max_yield,
        'min_remainder': optimize_min_remainder,
    }[mode]

    for f in sweep:
        b = base_budget * f
        scored_b = compute_scores(scored.drop(columns=[c for c in ['ytm_norm', 'horizon_fit',
                                                                    'budget_usage', 'score']
                                                       if c in scored.columns], errors='ignore'),
                                  b, horizon_years, max_share)
        result = optimizer(scored_b, b, max_share)
        if result is None:
            rows.append({'budget': b, 'weighted_ytm': float('nan'),
                         'budget_used_pct': 0.0, 'positions': 0})
        else:
            rows.append({
                'budget': b,
                'weighted_ytm': result['weighted_ytm'] * 100,
                'budget_used_pct': result['total_cost'] / b * 100,
                'positions': len(result['positions']),
            })
    return pd.DataFrame(rows)


def position_cashflow(price: float, nominal: float, coupon_rate: float,
                      years: float, freq: int, quantity: int) -> pd.DataFrame:
    """Per-period cashflow timeline (period 0 is the purchase outflow)."""
    coupon = nominal * coupon_rate / freq
    n_periods = max(round(years * freq), 1)

    rows = [{'period': 0, 'years': 0.0, 'cashflow': -price * quantity, 'kind': 'invest'}]
    for t in range(1, n_periods + 1):
        cf = coupon * quantity
        kind = 'coupon'
        if t == n_periods:
            cf += nominal * quantity
            kind = 'coupon+nominal'
        rows.append({'period': t, 'years': t / freq, 'cashflow': cf, 'kind': kind})

    df = pd.DataFrame(rows)
    df['cumulative'] = df['cashflow'].cumsum()
    return df


def to_excel_bytes(scenario: dict, market: pd.DataFrame, inputs: dict) -> bytes:
    """Serialize scenario + market + user inputs into an in-memory .xlsx."""
    buffer = io.BytesIO()
    inputs_df = pd.DataFrame(list(inputs.items()), columns=['Параметр', 'Значення'])
    positions_df = pd.DataFrame(scenario['positions']) if scenario else pd.DataFrame()

    summary_df = pd.DataFrame([
        {'Метрика': 'Режим оптимізації', 'Значення': scenario['mode'] if scenario else 'n/a'},
        {'Метрика': 'Кількість випусків', 'Значення': len(scenario['positions']) if scenario else 0},
        {'Метрика': 'Загальна вартість', 'Значення': scenario['total_cost'] if scenario else 0},
        {'Метрика': 'Залишок коштів', 'Значення': scenario['remaining'] if scenario else 0},
        {'Метрика': 'Зважений YTM', 'Значення': scenario['weighted_ytm'] if scenario else 0},
    ])

    with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
        inputs_df.to_excel(writer, index=False, sheet_name='Параметри')
        summary_df.to_excel(writer, index=False, sheet_name='Підсумок')
        positions_df.to_excel(writer, index=False, sheet_name='Портфель')
        market.to_excel(writer, index=False, sheet_name='Ринок ОВДП')

    buffer.seek(0)
    return buffer.getvalue()
