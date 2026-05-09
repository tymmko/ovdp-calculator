"""Streamlit UI for the OVDP calculator. Run with: streamlit run app.py"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ovdp_core as core


st.set_page_config(
    page_title='Калькулятор ОВДП',
    page_icon='📈',
    layout='wide',
    initial_sidebar_state='expanded',
)

st.markdown("""
<style>
    .main .block-container { padding-top: 2rem; padding-bottom: 3rem; }
    h1 { font-weight: 700; letter-spacing: -0.02em; }
    [data-testid="stMetricValue"] { font-size: 1.6rem; }
    [data-testid="stMetricLabel"] { font-size: 0.85rem; opacity: 0.75; }
    .stTabs [data-baseweb="tab-list"] { gap: 0.5rem; }
    .stTabs [data-baseweb="tab"] {
        padding: 0.6rem 1.2rem;
        border-radius: 8px 8px 0 0;
        font-weight: 500;
    }
    div[data-testid="stExpander"] { border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

PLOTLY_TEMPLATE = 'plotly_white'

with st.sidebar:
    st.title('📈 Калькулятор ОВДП')
    st.caption('Інвестиційний менеджмент')

    st.divider()
    st.subheader('Параметри інвестора')

    budget = st.number_input(
        'Бюджет', min_value=0, max_value=100_000_000, value=100_000, step=10_000,
        help='Скільки готові інвестувати в обраній валюті.',
    )
    horizon = st.slider(
        'Горизонт інвестування (роки)', 0.5, 15.0, 5.0, 0.5,
        help='Бажаний строк до погашення.',
    )
    currency = st.selectbox('Валюта', ['UAH', 'USD', 'EUR'], index=0)
    min_ytm = st.slider(
        'Мінімальна YTM (%)', 0.0, 30.0, 15.0, 0.5,
        help='Випуски з нижчою дохідністю буде відсіяно.',
    ) / 100
    max_share = st.slider(
        'Макс. частка одного випуску', 0.05, 1.0, 0.30, 0.05,
        help='Diversification cap. 0.30 = жоден випуск не більше 30% портфеля.',
    )
    discount_rate = st.slider(
        'Ставка дисконту для NPV (%)', 0.0, 50.0, 20.0, 0.5,
    ) / 100

    st.divider()
    if st.button('🔄 Оновити дані', use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    st.caption('💡 Параметри застосовуються миттєво.')

st.title('Підбір ОВДП під бюджет і горизонт')
st.caption('Завантаження ринку → YTM → оптимізація портфеля у трьох режимах')

errors, warns = core.validate_inputs(budget, horizon, currency, min_ytm, max_share)
if errors:
    for e in errors:
        st.error(e)
    st.stop()
for w in warns:
    st.warning(w)


@st.cache_data(show_spinner=False, ttl=3600)
def load_market() -> tuple[pd.DataFrame, str]:
    raw, src = core.load_ovdp_data()
    cleaned, _log = core.clean_ovdp_data(raw)
    return cleaned, src


market, source = load_market()
filtered, filter_log = core.filter_ovdp(market, currency, horizon)

filtered = filtered.copy()
filtered['ytm'] = filtered.apply(
    lambda r: core.calculate_ytm(r['price'], r['nominal'], r['coupon_rate'],
                                 r['years_to_maturity'], int(r.get('coupon_freq', 2))),
    axis=1,
)
if min_ytm > 0:
    filtered = filtered[filtered['ytm'] >= min_ytm].reset_index(drop=True)

if len(filtered) == 0:
    st.error('Жодна ОВДП не пройшла фільтри. Послабте обмеження (горизонт або мін. YTM).')
    st.stop()

scored = core.compute_scores(filtered, budget, horizon, max_share)
scenarios = core.optimize_all(scored, budget, max_share)

active_mode = st.radio(
    'Режим оптимізації',
    options=['balanced', 'max_yield', 'min_remainder'],
    format_func=lambda m: {
        'balanced': '⚖️  Баланс (scoring)',
        'max_yield': '🏆 Максимальна дохідність',
        'min_remainder': '💰 Мінімальний залишок',
    }[m],
    horizontal=True,
    index=0,
)
scenario = scenarios[active_mode]

if scenario is None:
    st.error('Не вдалося побудувати портфель у цьому режимі. Спробуйте інший.')
    st.stop()


c1, c2, c3, c4 = st.columns(4)
c1.metric(
    'Зважений YTM',
    f"{scenario['weighted_ytm']*100:.2f}%",
    help='Середньозважена YTM портфеля (за вартістю).',
)
c2.metric(
    'Інвестовано',
    f"{scenario['total_cost']:,.0f} {currency}",
    delta=f"{scenario['total_cost']/budget*100:.1f}% бюджету",
    delta_color='off',
)
c3.metric(
    'Залишок',
    f"{scenario['remaining']:,.0f} {currency}",
    delta=f"-{scenario['remaining']/budget*100:.1f}%",
    delta_color='inverse',
)
c4.metric(
    'Кількість випусків',
    f"{len(scenario['positions'])}",
    help='Чим більше — тим краща диверсифікація.',
)

st.divider()

tab_portfolio, tab_market, tab_compare, tab_cashflow, tab_sens, tab_edge = st.tabs([
    '🎯 Портфель',
    '📊 Ринок',
    '🆚 Сценарії',
    '💸 Грошовий потік',
    '🎚 Sensitivity',
    '⚠️ Edge cases',
])

with tab_portfolio:
    positions = pd.DataFrame(scenario['positions'])
    st.subheader('Рекомендований портфель')

    show_cols = ['series', 'isin', 'quantity', 'price', 'cost', 'ytm', 'years']
    if 'score' in positions.columns:
        show_cols.append('score')

    display = positions[show_cols].rename(columns={
        'series': 'Серія', 'isin': 'ISIN', 'quantity': 'Кількість',
        'price': 'Ціна', 'cost': 'Вартість', 'ytm': 'YTM',
        'years': 'Років до погашення', 'score': 'Score',
    })
    st.dataframe(
        display.style.format({
            'Ціна': '{:.2f}', 'Вартість': '{:,.0f}',
            'YTM': '{:.2%}', 'Років до погашення': '{:.1f}',
            'Score': '{:.4f}',
        }),
        use_container_width=True,
        hide_index=True,
    )

    col_pie, col_bar = st.columns(2)

    with col_pie:
        st.markdown('**Структура портфеля**')
        if scenario['remaining'] > 0:
            pie_df = pd.concat([
                positions[['series', 'cost']],
                pd.DataFrame([{'series': 'Залишок коштів', 'cost': scenario['remaining']}]),
            ])
        else:
            pie_df = positions[['series', 'cost']]
        fig = px.pie(pie_df, values='cost', names='series',
                     template=PLOTLY_TEMPLATE, hole=0.5)
        fig.update_traces(textposition='outside', textinfo='label+percent')
        fig.update_layout(showlegend=False, margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    with col_bar:
        st.markdown('**YTM по позиціях**')
        fig = px.bar(
            positions, x='series', y=positions['ytm'] * 100,
            template=PLOTLY_TEMPLATE,
            labels={'x': 'Серія', 'y': 'YTM (%)'},
            color=positions['ytm'] * 100,
            color_continuous_scale='Viridis',
        )
        fig.update_layout(showlegend=False, coloraxis_showscale=False,
                          margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    inputs = {
        'Бюджет': budget, 'Горизонт (років)': horizon, 'Валюта': currency,
        'Мін. YTM (%)': min_ytm * 100, 'Макс. частка випуску': max_share,
        'Ставка дисконту (%)': discount_rate * 100,
        'Режим': active_mode,
    }
    excel_bytes = core.to_excel_bytes(scenario, market, inputs)
    st.download_button(
        '📥 Експортувати в Excel',
        data=excel_bytes,
        file_name='ovdp_portfolio.xlsx',
        mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
    )

with tab_market:
    st.subheader('Ринок ОВДП')
    st.caption(f'Джерело: `{source}` · {len(market)} випусків після очищення')

    yc = market.copy()
    yc['ytm'] = yc.apply(
        lambda r: core.calculate_ytm(r['price'], r['nominal'], r['coupon_rate'],
                                     r['years_to_maturity'], int(r.get('coupon_freq', 2))),
        axis=1,
    )
    yc = yc.dropna(subset=['ytm'])

    fig = px.scatter(
        yc, x='years_to_maturity', y=yc['ytm'] * 100,
        color='currency', size='price',
        hover_data=['series', 'isin', 'coupon_rate'],
        template=PLOTLY_TEMPLATE,
        labels={'years_to_maturity': 'Роки до погашення', 'y': 'YTM (%)',
                'currency': 'Валюта'},
        title='Yield curve — YTM vs строк до погашення',
    )
    fig.add_vline(x=horizon, line_dash='dash', line_color='gray',
                  annotation_text=f'Горизонт {horizon} р.', annotation_position='top')
    fig.update_layout(margin=dict(t=50, b=10, l=10, r=10))
    st.plotly_chart(fig, use_container_width=True)

    with st.expander('Повний список ОВДП'):
        st.dataframe(
            yc[['series', 'isin', 'currency', 'price', 'coupon_rate',
                'years_to_maturity', 'ytm']].style.format({
                'price': '{:.2f}', 'coupon_rate': '{:.2%}',
                'years_to_maturity': '{:.2f}', 'ytm': '{:.2%}',
            }),
            use_container_width=True,
            hide_index=True,
        )

    with st.expander('Лог обробки'):
        for line in filter_log:
            st.text(line)

with tab_compare:
    st.subheader('Порівняння трьох режимів')

    rows = []
    for mode_key, label in [('max_yield', 'Макс. дохідність'),
                            ('min_remainder', 'Мін. залишок'),
                            ('balanced', 'Баланс')]:
        s = scenarios[mode_key]
        if s is None:
            continue
        rows.append({
            'Режим': label,
            'Випусків': len(s['positions']),
            'Інвестовано': s['total_cost'],
            'Залишок': s['remaining'],
            'Зважений YTM (%)': s['weighted_ytm'] * 100,
            'Використання бюджету (%)': s['total_cost'] / budget * 100,
        })
    cmp = pd.DataFrame(rows)
    st.dataframe(
        cmp.style.format({
            'Інвестовано': '{:,.0f}', 'Залишок': '{:,.0f}',
            'Зважений YTM (%)': '{:.2f}', 'Використання бюджету (%)': '{:.1f}',
        }),
        use_container_width=True,
        hide_index=True,
    )

    fig = go.Figure()
    fig.add_trace(go.Bar(name='Інвестовано', x=cmp['Режим'], y=cmp['Інвестовано'],
                         marker_color='#2563eb'))
    fig.add_trace(go.Bar(name='Залишок', x=cmp['Режим'], y=cmp['Залишок'],
                         marker_color='#e5e7eb'))
    fig.update_layout(barmode='stack', template=PLOTLY_TEMPLATE,
                      title='Використання бюджету',
                      margin=dict(t=50, b=10, l=10, r=10))
    st.plotly_chart(fig, use_container_width=True)

    fig2 = px.bar(
        cmp, x='Режим', y='Зважений YTM (%)',
        template=PLOTLY_TEMPLATE,
        color='Зважений YTM (%)',
        color_continuous_scale='Viridis',
        title='Зважений YTM портфеля',
    )
    fig2.update_layout(coloraxis_showscale=False, margin=dict(t=50, b=10, l=10, r=10))
    st.plotly_chart(fig2, use_container_width=True)

with tab_cashflow:
    st.subheader('Очікуваний грошовий потік')
    series_options = [p['series'] for p in scenario['positions']]
    selected = st.selectbox('Випуск', series_options, index=0)
    pos = next(p for p in scenario['positions'] if p['series'] == selected)
    src_row = filtered[filtered['series'] == selected].iloc[0]

    cf = core.position_cashflow(
        pos['price'], src_row['nominal'], src_row['coupon_rate'],
        src_row['years_to_maturity'], int(src_row.get('coupon_freq', 2)),
        pos['quantity'],
    )

    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(
            cf, x='years', y='cashflow', color='kind',
            template=PLOTLY_TEMPLATE,
            title=f'Грошовий потік: {selected} ({pos["quantity"]} шт.)',
            labels={'years': 'Рік', 'cashflow': 'Грошовий потік',
                    'kind': 'Тип'},
            color_discrete_map={'invest': '#dc2626', 'coupon': '#3b82f6',
                                'coupon+nominal': '#16a34a'},
        )
        fig.update_layout(margin=dict(t=50, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.area(
            cf, x='years', y='cumulative',
            template=PLOTLY_TEMPLATE,
            title='Кумулятивний грошовий потік',
            labels={'years': 'Рік', 'cumulative': 'Накопичено'},
        )
        fig.add_hline(y=0, line_dash='dash', line_color='gray')
        fig.update_layout(margin=dict(t=50, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    npv = core.calculate_npv(
        pos['price'], src_row['nominal'], src_row['coupon_rate'],
        src_row['years_to_maturity'], int(src_row.get('coupon_freq', 2)),
        pos['quantity'], discount_rate,
    )
    st.info(f"NPV позиції при ставці дисконту {discount_rate:.1%}: **{npv:,.2f} {currency}**")

    st.divider()
    st.markdown('**Портфельні метрики (сума по всіх позиціях)**')
    pm = core.portfolio_metrics(scenario, filtered, discount_rate)
    if pm:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric('NPV портфеля', f"{pm['npv']:,.0f} {currency}",
                  help=f"Σ q_i (Σ CF_t/(1+r/m)^t − P_i) при r = {discount_rate:.1%}")
        m2.metric('Загальний приплив', f"{pm['total_inflow']:,.0f} {currency}",
                  help='Сума всіх купонів + номіналу при погашенні (недисконтовано)')
        m3.metric('ROI total', f"{pm['roi_total']*100:.2f}%",
                  help='(Приплив − Інвестовано) / Інвестовано')
        m4.metric('ROI annual (CAGR)', f"{pm['roi_annual']*100:.2f}%",
                  help='(Приплив / Інвестовано)^(1/T̄) − 1, T̄ — зважена тривалість')

with tab_sens:
    st.subheader('Sensitivity: як бюджет впливає на портфель')
    st.caption('Перебираємо бюджет −50%…+50% від поточного, з тим самим горизонтом і режимом.')

    sweep = (0.5, 0.75, 1.0, 1.25, 1.5)
    sens = core.sensitivity_budget(filtered, budget, horizon, max_share,
                                   sweep=sweep, mode=active_mode)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=sens['budget'], y=sens['weighted_ytm'],
        mode='lines+markers', name='Зважений YTM (%)',
        line=dict(color='#2563eb', width=3),
    ))
    fig.add_trace(go.Scatter(
        x=sens['budget'], y=sens['budget_used_pct'],
        mode='lines+markers', name='Використано бюджету (%)',
        line=dict(color='#16a34a', width=3, dash='dot'),
        yaxis='y2',
    ))
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        xaxis_title='Бюджет',
        yaxis=dict(title='Зважений YTM (%)', side='left'),
        yaxis2=dict(title='Використано бюджету (%)', overlaying='y', side='right'),
        margin=dict(t=20, b=10, l=10, r=10),
        legend=dict(orientation='h', y=-0.2),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        sens.style.format({
            'budget': '{:,.0f}', 'weighted_ytm': '{:.2f}',
            'budget_used_pct': '{:.1f}',
        }),
        use_container_width=True,
        hide_index=True,
    )

with tab_edge:
    st.subheader('Демо edge cases')
    st.caption('Перевіряємо стійкість до некоректних вхідних даних.')

    cases = [
        ('Бюджет = 0', 0, 5, 'UAH', 0.0, 0.30),
        ('Бюджет 100 грн (менший за найдешевшу ОВДП)', 100, 5, 'UAH', 0.0, 0.30),
        ('Горизонт 50 років', budget, 50, 'UAH', 0.0, 0.30),
        ('Невідома валюта', budget, 5, 'JPY', 0.0, 0.30),
        ('Max share = 0', budget, 5, 'UAH', 0.0, 0.0),
    ]

    for label, b, h, c, mi, ms in cases:
        with st.expander(label):
            errs, ws = core.validate_inputs(b, h, c, mi, ms)
            if errs:
                for e in errs:
                    st.error(e)
            if ws:
                for w in ws:
                    st.warning(w)
            if not errs and not ws:
                st.success('Параметри валідні.')

st.divider()
st.caption(
    'Калькулятор не є фінансовою порадою. Не враховує податки, ліквідність, '
    'кредитний ризик і зміну ринкових ставок.'
)
