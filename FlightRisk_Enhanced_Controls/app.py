"""FlightRisk — polished, customer-facing Streamlit application.
Run with: streamlit run app.py
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from html import escape

import streamlit as st
import streamlit.components.v1 as components

from inference import (load_bundle, airport_details, airport_label, load_live_weather,
                       predict_flight, route_entry, scheduled_times, holiday_features)
from map_visual import route_map_html
from explanations import condition_explanations, holiday_name_on
from presentation import traveller_planning_times
from scheduled_flights import fetch_verified_flights, ScheduleError

st.set_page_config(page_title='FlightRisk | Know before you go', page_icon='✈',
                   layout='wide', initial_sidebar_state='collapsed')

st.markdown('''<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root{--navy:#081321;--panel:#0d2031;--panel2:#12293b;--line:#264052;--mint:#75eed4;--text:#edf7fb;--muted:#9bb2c0}
html,body,[data-testid="stApp"],.stApp{background:#081321!important;color:#edf7fb!important;font-family:'DM Sans',sans-serif!important}
[data-testid="stApp"]{background:radial-gradient(ellipse 58% 39% at 78% 4%,#1643549c,transparent 70%),#081321!important}
[data-testid="stHeader"]{background:transparent!important}
[data-testid="stDecoration"], [data-testid="stToolbar"], #MainMenu,footer{visibility:hidden!important}
.block-container{max-width:1350px!important;padding:2.0rem 2.7rem 3.5rem!important}
@media(max-width:700px){.block-container{padding:1.4rem 1rem 2rem!important}}
.nav{display:flex;justify-content:space-between;align-items:center;padding-bottom:20px;margin-bottom:34px;border-bottom:1px solid #ffffff1c}
.brand{display:flex;align-items:center;gap:11px;color:#f1f9fc;font-family:Manrope,sans-serif;font-size:22px;font-weight:800;letter-spacing:-.9px}
.brand-mark{border-radius:13px;background:#75eed4;color:#0b2430;width:43px;height:43px;display:inline-flex;align-items:center;justify-content:center;font-size:26px;line-height:1}
.brand .accent{color:#75eed4}
.tag{border:1px solid #2a4c5a;border-radius:40px;color:#c4e7e6;font-size:11px;letter-spacing:1px;padding:10px 13px;font-weight:700}
.tagdot{display:inline-block;width:7px;height:7px;margin-right:8px;border-radius:50%;background:#75eed4}
.hero-eyebrow{font-size:11px;letter-spacing:2.3px;color:#75eed4;font-weight:800;text-transform:uppercase;margin:4px 0 13px}
.hero-heading{font-family:Manrope,sans-serif;font-size:clamp(37px,4.5vw,64px);font-weight:800;line-height:1.12;letter-spacing:-2.8px;margin:0 0 15px;color:#f2f9fb}
.hero-heading .mint{color:#75eed4}
.hero-sub{color:#a9bdc8;line-height:1.75;font-size:15px;max-width:625px;margin:0 0 34px}
.panelhead{font-family:Manrope,sans-serif;font-size:18px;font-weight:800;letter-spacing:-.4px;color:#f2fbff;margin:0 0 6px}
.panelsub{font-size:12px;color:#a0b7c4;line-height:1.55;margin-bottom:12px}
[data-testid="stVerticalBlockBorderWrapper"]{background:#0d2031!important;border:1px solid #284154!important;border-radius:18px!important;box-shadow:0 12px 34px #0002!important}
[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stVerticalBlock"]{gap:.75rem!important}
[data-testid="stWidgetLabel"] p{font-size:12px!important;font-weight:700!important;color:#a7bfca!important}
[data-baseweb="select"] > div,[data-baseweb="input"] > div,[data-baseweb="input"] input,[data-testid="stDateInput"] input,[data-testid="stTimeInput"] input{
  background:#132b3e!important;border-color:#355366!important;color:#effbfc!important;border-radius:10px!important;}
[data-baseweb="select"] span{color:#f2fbfc!important}
[data-testid="stRadio"] label{color:#e9f5f9!important}
[data-testid="stButton"] button[kind="primary"]{width:100%;border-radius:11px!important;padding:.72rem 1rem!important;background:#75eed4!important;color:#06212b!important;font-weight:800!important;border:0!important;box-shadow:0 13px 26px #75eed414!important}
[data-testid="stButton"] button[kind="primary"] p{color:#06212b!important;font-size:15px!important;font-weight:800!important}
[data-testid="stButton"] button[kind="primary"]:hover{background:#a2ffe9!important}
.small-note{font-size:11px;color:#85a1b0;line-height:1.65;margin-top:6px}
.routebar{background:#0e2638;border:1px solid #294758;border-radius:14px;display:grid;grid-template-columns:1fr 55px 1fr;gap:10px;align-items:center;padding:17px 20px;margin-top:12px}
.routebar .iata{font-family:Manrope,sans-serif;font-size:24px;font-weight:800;letter-spacing:-.6px;color:#f4fbfc}
.routebar .city{font-size:12px;color:#adc4cf;margin-top:3px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.routebar .arrow{color:#75eed4;font-size:22px;text-align:center}
.routebar .right{text-align:right}
.results{margin-top:23px;border-radius:18px;border:1px solid #35565e;background:linear-gradient(124deg,#112f3e,#102337 67%);padding:26px 29px;box-shadow:0 17px 48px #0002}
.results .eyebrow{color:#75eed4;text-transform:uppercase;letter-spacing:1.65px;font-size:11px;font-weight:800;margin-bottom:14px}
.result-flex{display:flex;align-items:center;gap:30px;flex-wrap:wrap}
.risk-number{font-family:Manrope,sans-serif;color:#f7fdfd;font-size:clamp(65px,8vw,105px);font-weight:800;letter-spacing:-5px;line-height:1;min-width:245px;white-space:nowrap}
.risk-number span{font-size:.54em;color:#75eed4;letter-spacing:-2px}
.risk-label{font-family:Manrope,sans-serif;color:#e9f9f9;font-size:20px;font-weight:700;max-width:570px;line-height:1.45}
.risk-caption{color:#aac3ce;font-size:12px;line-height:1.75;margin-top:9px;max-width:610px}
.detail-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:13px;margin-top:23px}
.detailbox{border:1px solid #345365;background:#102a3b;border-radius:12px;padding:16px 18px;min-width:0}
.detailbox .ey{font-size:10px;color:#9bbac6;letter-spacing:1.1px;text-transform:uppercase;font-weight:800;margin-bottom:8px}
.detailbox .big{font-family:Manrope,sans-serif;font-weight:800;font-size:23px;color:#effafd;letter-spacing:-.6px}
.detailbox .tiny{font-size:11px;color:#8caebc;margin-top:6px}
.results-foot{font-size:11px;line-height:1.65;color:#86a7b3;margin-top:17px}
.footerline{display:flex;flex-wrap:wrap;justify-content:space-between;gap:15px;border-top:1px solid #203948;padding-top:18px;margin-top:27px;color:#7d9ba9;font-size:11px}
@media(max-width:700px){.tag{display:none}.routebar{padding:12px;grid-template-columns:1fr 35px 1fr}.routebar .iata{font-size:20px}.result-flex{gap:13px}.risk-number{min-width:0}.detail-grid{grid-template-columns:1fr}.results{padding:19px}}

.flight-context{margin-top:15px;background:#0d2333;border:1px solid #2d485b;border-radius:15px;padding:19px 22px}
.context-title{font-family:Manrope,sans-serif;font-weight:800;font-size:14px;color:#eaf9fb;margin-bottom:11px}
.context-pills{display:flex;gap:8px;flex-wrap:wrap}
.context-pill{border:1px solid #36596a;background:#122f40;border-radius:999px;padding:9px 12px;font-size:11px;color:#c4e2e7;font-weight:700}
.context-weather{margin-top:12px;font-size:12px;color:#a9e8dc;line-height:1.6}
.context-note{font-size:11px;line-height:1.7;color:#8eabb8;margin-top:12px}

.intent-hint{margin-top:11px;border-radius:11px;border:1px solid #3a6470;background:#122e3f;padding:12px 15px;color:#c6e4eb;font-size:12px;line-height:1.6}
.condition-heading{font-family:Manrope,sans-serif;color:#f1fcfc;font-weight:800;font-size:17px;margin:21px 0 12px}
.condition-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-top:12px}
.condition-card{background:#10283a;border:1px solid #315064;border-radius:13px;padding:17px 17px;min-width:0}
.condition-card .kicker{font-size:11px;color:#9fc1cc;font-weight:800;letter-spacing:.65px;margin-bottom:8px}
.condition-card .primary{font-family:Manrope,sans-serif;font-weight:800;color:#f0fafb;font-size:14px;line-height:1.45}
.condition-card .secondary{font-size:11px;color:#9cbac7;margin-top:7px;line-height:1.7}
@media(max-width:800px){.condition-grid{grid-template-columns:1fr}}
.explainer{margin-top:14px;background:#0d2c3c;border:1px solid #355d68;border-radius:13px;padding:15px 19px}
.explainer .head{font-size:13px;font-weight:800;color:#c7fff0;margin-bottom:7px}
.explainer .copy{font-size:12px;line-height:1.7;color:#c2dbe3}
.reasons{margin-top:14px;background:#102739;border:1px solid #355465;border-radius:13px;padding:17px 19px}
.reasons .head{font-size:14px;font-weight:800;color:#effafc;margin-bottom:8px}
.reasons .item{font-size:12px;line-height:1.7;color:#c1d9e1;margin-top:8px}
.reasons .note{font-size:11px;color:#95b1be;margin-top:11px;line-height:1.6}

.view-switch [data-testid="stRadio"]{background:#112b3c;border:1px solid #345363;border-radius:13px;padding:5px 11px}
.primary-summary{display:flex;gap:20px;align-items:center;flex-wrap:wrap}
.risk-pill{display:inline-block;padding:7px 13px;border:1px solid #47716f;border-radius:999px;font-size:12px;font-weight:800;color:#96f9dc;background:#173c42}
.summary-title{font-family:Manrope,sans-serif;font-size:clamp(19px,2.6vw,27px);font-weight:800;color:#f1fbfd;line-height:1.4}
.summary-strap{font-size:13px;color:#c4d9df;line-height:1.7;margin-top:10px}
.summary-fine{font-size:12px;color:#a9c3cb;line-height:1.75;margin-top:8px}
.mini-meta{margin:13px 0 0;display:flex;gap:10px;flex-wrap:wrap}
.mini-meta span{color:#b8d2da;font-size:11px;padding:7px 10px;border:1px solid #2c5160;border-radius:9px;background:#123142}
.status-line{color:#a5c8cb;font-size:12px;line-height:1.75;margin-top:10px}

</style>''',unsafe_allow_html=True)



meta, routes, model, arrival_model = load_bundle()

# Only real provider records can be selected. Existing trained historical routes
# are used exclusively to decide which verified flights the ML model supports.
allowed_routes=set(map(tuple,routes[['airline','origin','dest']].itertuples(index=False,name=None)))
airport_catalog=meta['origin_airport_metadata']

def _secret(name):
    import os
    value=os.environ.get(name,'')
    if value:
        return value
    try:
        return st.secrets.get(name,'')
    except (FileNotFoundError,KeyError,AttributeError):
        return ''

@st.cache_data(ttl=600,show_spinner=False)
def _schedule_search(airport,flight_date,search_side):
    return fetch_verified_flights(airport,flight_date,allowed_routes,airport_catalog,
                                 airlabs_key=_secret('AIRLABS_API_KEY'),
                                 aviationstack_key=_secret('AVIATIONSTACK_API_KEY'),search_side=search_side)

st.markdown('''<div class="nav"><div class="brand"><span class="brand-mark">✈</span> FlightRisk<span class="accent">.</span></div>
<div class="tag"><span class="tagdot"></span>TRAVEL PLANNER</div></div>
<div class="hero-eyebrow">Better travel planning</div>
<h1 class="hero-heading">Choose your flight.<br><span class="mint">Plan your journey.</span></h1>
<p class="hero-sub">Select a real scheduled flight to see your recommended airport or pickup time.</p>''',unsafe_allow_html=True)

left, right = st.columns([.95,1.45],gap='large')
selected=None
with left:
    with st.container(border=True):
        st.markdown('<div class="panelhead">Find your flight</div><div class="panelsub">Only flights found in an actual timetable are available.</div>',unsafe_allow_html=True)
        journey=st.radio('I want to…',options=['Check my flight','Pick someone up'],horizontal=True,key='journey')
        search_side='arrival' if journey=='Pick someone up' else 'departure'
        airport_codes=sorted(set(routes['dest' if search_side=='arrival' else 'origin']),
                             key=lambda c:airport_label(c,meta))
        default_airport='ATL' if 'ATL' in airport_codes else airport_codes[0]
        search_airport=st.selectbox('Arrival airport' if search_side=='arrival' else 'Departure airport',
                                    airport_codes,index=airport_codes.index(default_airport),
                                    format_func=lambda c:airport_label(c,meta),key='search_airport')
        # A schedule provider verifies the existence of a flight; users cannot
        # choose arbitrarily distant dates unsupported by available timetables.
        today=datetime.now(ZoneInfo(airport_details(search_airport,meta)['timezone'])).date()
        # Free schedules: only a short live window. Offer future dates only when
        # a long-range provider is configured, so unsupported choices are not misleading.
        has_paid_schedules=bool(_secret('AVIATIONSTACK_API_KEY'))
        max_day=today+timedelta(days=365) if has_paid_schedules else today+timedelta(days=1)
        search_day=st.date_input('Travel date',value=today,min_value=today,
                                 max_value=max_day,format='DD/MM/YYYY',key='search_day')
        if has_paid_schedules:
            st.caption('Choose a published flight from the selected date. Schedule availability varies by airport.')
        else:
            st.caption('AirLabs shows published flights in the next 10 hours, including early next-day flights. No invented flights.')
        if st.button('Find scheduled flights',use_container_width=True):
            try:
                with st.spinner('Checking published flight schedules…'):
                    found,provider_note=_schedule_search(search_airport,search_day,search_side)
                st.session_state['schedule_search']=(search_airport,search_day,search_side,found,provider_note)
                if not found:
                    st.info('No matching flights found in the live schedule window. Try a busy US airport such as Atlanta, New York JFK or Los Angeles, or check again later.')
            except (ScheduleError,Exception) as e:
                st.session_state.pop('schedule_search',None)
                if isinstance(e,ScheduleError):
                    st.warning(str(e))
                else:
                    st.error('The flight schedule service could not be reached. No flights have been invented.')
        state=st.session_state.get('schedule_search')
        if state and state[0:3]==(search_airport,search_day,search_side) and state[3]:
            found=state[3]
            cities={c:airport_details(c,meta)['city'] for c in set(f.dest for f in found)}
            selected=st.selectbox('Select your actual scheduled flight',found,
                                  format_func=lambda f:f.label(cities),key='scheduled_flight')
            st.caption(f'Schedule source: {state[4]}. Scheduled times may change.')
        check=st.button('Get my travel plan  →',type='primary',use_container_width=True,
                        disabled=selected is None)
        st.markdown('<div class="small-note">Please verify current flight status with your airline before travelling.</div>',unsafe_allow_html=True)

with right:
    if selected is not None:
        origin,dest=selected.origin,selected.dest
        components.html(route_map_html(origin,dest,meta),height=479,scrolling=False)
        o=airport_details(origin,meta);d=airport_details(dest,meta)
        st.markdown(f'''<div class="routebar"><div><div class="iata">{escape(origin)}</div><div class="city">{escape(o['city'])}</div></div>
            <div class="arrow">✈</div><div class="right"><div class="iata">{escape(dest)}</div><div class="city">{escape(d['city'])}</div></div></div>''',unsafe_allow_html=True)
    else:
        st.markdown('''<div style="background:#0d2031;border:1px solid #284154;min-height:340px;border-radius:18px;display:flex;align-items:center;justify-content:center;text-align:center;padding:35px;color:#a8bdc9;line-height:1.8">
        <div>✈<br><b style="color:#effbfc">Your route will appear here</b><br>First select a flight from a verified schedule.</div></div>''',unsafe_allow_html=True)

if selected is not None:
    airline,origin,dest=selected.airline,selected.origin,selected.dest
    travel_date=selected.departure.date()
    departure_time=selected.departure.time().replace(tzinfo=None)
    query=(journey,selected.number,airline,origin,dest,selected.departure.isoformat(),selected.arrival.isoformat())
else:
    query=None

if check and selected is not None:
    try:
        duration=(selected.arrival.astimezone(timezone.utc)-selected.departure.astimezone(timezone.utc)).total_seconds()/60
        with st.spinner('Calculating your travel plan…'):
            weather,wx_note=load_live_weather(origin,dest,selected.departure,selected.arrival)
            result=predict_flight(airline,origin,dest,travel_date,departure_time,weather=weather,
                                  sched_elapsed_override=duration,scheduled_arrival_override=selected.arrival)
        st.session_state['result']=(query,result,wx_note,weather)
    except Exception:
        st.error('We could not estimate this verified flight. Please select another flight.')
        st.session_state.pop('result',None)

if 'result' in st.session_state:
    last_query,res,wx_note,weather=st.session_state['result']
    if last_query == query:
        plan = traveller_planning_times(
            scheduled_departure=res.scheduled_departure,
            typical_scheduled_arrival=res.typical_scheduled_arrival,
            predicted_arrival_delay_minutes=res.arrival_delay_minutes,
            typical_absolute_error_minutes=28.6,
            preflight_arrival_minutes=120,
            pickup_exit_minutes=30,
        )
        pct=int(round(res.late_probability*100))
        if pct < 25:
            risk_line='Lower historical risk of a 15+ minute arrival delay.'
        elif pct < 50:
            risk_line='Some chance of a 15+ minute arrival delay.'
        else:
            risk_line='Higher historical risk of a 15+ minute arrival delay.'

        # Both modes use the SAME trained arrival-delay classifier. The app
        # deliberately makes no claim about departure delay without a dedicated
        # departure-delay model.
        if journey=='Pick someone up':
            lead_title='Be at the arrivals area around'
            lead_value=escape(plan['pickup_time'])
            lead_note=escape(plan['pickup_date_label']) + ' · Allow around 30 minutes after landing to reach arrivals.'
            side_title='Typical scheduled arrival'
            side_value=escape(plan['usual_arrival'])
            side_note=escape(plan['arrival_date_label']) + ' · Based on historical route schedules'
            middle_title='Chance of 15+ min arrival delay'
            middle_value=f'{pct}%'
            middle_note=escape(risk_line)
            result_note='Approximate pickup time; the arrival model has had around 29 minutes average error in historical testing. Check the airline before leaving.'
        else:
            lead_title='Be at the departure airport by'
            lead_value=escape(plan['airport_arrival_time'])
            lead_note=escape(plan['airport_date_label']) + ' · Recommended 2 hours before departure for check-in, baggage drop and security.'
            side_title='Scheduled departure'
            side_value=escape(plan['departure_time'])
            side_note=escape(plan['departure_date_label'])
            middle_title='Chance of 15+ min arrival delay'
            middle_value=f'{pct}%'
            middle_note=escape(risk_line)
            result_note='Delay percentage refers to arrival, not departure. The airport arrival time is travel guidance; check your airline’s latest schedule.'

        # Extrapolation messaging is kept in the documentation, not the primary travel card.

        st.markdown(f'''<div class="results" id="results">
          <div class="eyebrow">{'Your pickup plan' if journey=='Pick someone up' else 'Your airport plan'}</div>
          <div class="primary-summary"><div class="risk-number" style="font-size:clamp(48px,6.2vw,75px);letter-spacing:-3px">{lead_value}</div>
            <div><div class="summary-title">{escape(lead_title)}</div><div class="summary-strap">{escape(lead_note)}</div></div></div>
          <div class="detail-grid">
            <div class="detailbox"><div class="ey">{escape(side_title)}</div>
              <div class="big">{side_value}</div><div class="tiny">{side_note}</div></div>
            <div class="detailbox"><div class="ey">{escape(middle_title)}</div>
              <div class="big">{middle_value}</div><div class="tiny">{middle_note}</div></div>
          </div>
          <div class="results-foot">{escape(result_note)}</div>
        </div>''',unsafe_allow_html=True)

        days,is_holiday,near_holiday=holiday_features(travel_date)
        if is_holiday:
            holiday_primary=holiday_name_on(travel_date) or 'US federal holiday'
            holiday_secondary='Travel conditions may differ on holidays; this is not a proven cause of a particular delay.'
        elif near_holiday:
            holiday_primary='Near a US federal holiday'
            holiday_secondary='Holiday-related travel patterns may differ from typical days.'
        else:
            holiday_primary='No nearby federal holiday'
            holiday_secondary='No US federal holiday within three days.'

        wx_parts=[]
        for side,name in [('origin','Departure'),('dest','Arrival')]:
            w=weather.get(side,{})
            if all(w.get(k) is not None for k in ('temperature_2m','wind_speed_10m','precipitation')):
                wx_parts.append(f"{name}: {float(w['temperature_2m']):.0f}°C · wind {float(w['wind_speed_10m']):.0f} km/h · rain {float(w['precipitation']):.1f} mm")
        wx_primary='Available forecast' if wx_parts else 'Forecast not available'
        wx_secondary=(' | '.join(wx_parts) if wx_parts else
            'Weather data are used only for supported airports when a suitable near-term forecast exists. Otherwise the model falls back to historical patterns.')
        st.markdown(f'''<div class="condition-heading">Conditions to be aware of</div>
          <div class="condition-grid">
            <div class="condition-card"><div class="kicker">☁ WEATHER</div><div class="primary">{escape(wx_primary)}</div><div class="secondary">{escape(wx_secondary)}</div></div>
            <div class="condition-card"><div class="kicker">▦ HOLIDAY</div><div class="primary">{escape(holiday_primary)}</div><div class="secondary">{escape(holiday_secondary)}</div></div>
            <div class="condition-card"><div class="kicker">✈ ROUTE HISTORY</div><div class="primary">{escape(origin)} → {escape(dest)}</div><div class="secondary">The model uses past patterns for this airline, route, departure time and airports.</div></div>
          </div>''',unsafe_allow_html=True)

        possible=condition_explanations(weather,bool(is_holiday),bool(near_holiday))
        if possible:
            notes_html=''.join(f'<div class="item">• {escape(note)}</div>' for note in possible)
            st.markdown('<div class="reasons"><div class="head">Possible travel disruption factors</div>'+notes_html+
                '<div class="note">These factors can be associated with delays, but they do not prove why an individual flight will be delayed.</div></div>',unsafe_allow_html=True)


st.markdown('''<div class="footerline"><span>FlightRisk © 2026 · Know before you go.</span>
<span>Scheduled flight data from named providers · Historical delay model · Not live tracking</span></div>''',unsafe_allow_html=True)
