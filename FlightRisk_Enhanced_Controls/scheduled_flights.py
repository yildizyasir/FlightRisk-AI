"""Verified flight schedules, fetched from an actual flight data provider.

AirLabs: FREE, short-horizon airport schedule (<= 10h, coverage varies).
Aviationstack: PAID, confirmed future scheduled flights (tomorrow to <= 12 months).

Provider credentials must be supplied by Streamlit secrets or environment. No
schedule is invented; unsupported airlines/routes are filtered before display.
"""
from dataclasses import dataclass
from datetime import datetime, date, timezone, timedelta
from zoneinfo import ZoneInfo
import os
import requests

CARRIER_IATA = {
    'AS':'Alaska Airlines','G4':'Allegiant Air','AA':'American Airlines',
    'DL':'Delta Air Lines','MQ':'Envoy Air','F9':'Frontier Airlines',
    'HA':'Hawaiian Airlines','B6':'JetBlue Airways','OH':'PSA Airlines',
    'YX':'Republic Airways','OO':'SkyWest Airlines','WN':'Southwest Airlines',
    'NK':'Spirit Airlines','UA':'United Airlines',
}

class ScheduleError(RuntimeError):
    pass

@dataclass(frozen=True)
class ScheduledFlight:
    number: str
    airline: str
    origin: str
    dest: str
    departure: datetime
    arrival: datetime
    source: str

    def label(self, city_by_code=None):
        city_by_code=city_by_code or {}
        destination=city_by_code.get(self.dest,self.dest)
        return (f'{self.number} · {self.airline} · {destination} '
                f'· {self.departure:%H:%M} → {self.arrival:%H:%M}')


def _from_local(value, zone, flight_date=None):
    """Provider local wall time -> tz-aware instant. DST folds must be flagged separately."""
    if not value:
        return None
    try:
        value=str(value).replace('T',' ')
        # Future schedules may contain only HH:MM rather than a full local date.
        if len(value) <= 8 and flight_date is not None:
            parsed=datetime.combine(flight_date,datetime.strptime(value,"%H:%M:%S" if value.count(":")==2 else "%H:%M").time())
        else:
            parsed=datetime.fromisoformat(value)
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=ZoneInfo(zone))
    except (ValueError,KeyError):
        return None


def _resolve_times(dep, arr, origin, dest, airports, dep_timestamp=None, arr_timestamp=None, flight_date=None):
    """Prefer provider timestamps (unambiguous), else use documented airport-local times."""
    o=airports.get(origin,{})
    d=airports.get(dest,{})
    o_tz=o.get('timezone')
    d_tz=d.get('timezone')
    if not (o_tz and d_tz):
        return None
    try:
        start=(datetime.fromtimestamp(float(dep_timestamp),tz=timezone.utc).astimezone(ZoneInfo(o_tz))
               if dep_timestamp else _from_local(dep,o_tz,flight_date))
        end=(datetime.fromtimestamp(float(arr_timestamp),tz=timezone.utc).astimezone(ZoneInfo(d_tz))
             if arr_timestamp else _from_local(arr,d_tz,flight_date))
    except (ValueError,TypeError,OverflowError,KeyError):
        return None
    if not start or not end:
        return None
    # A time-only arrival may be on the next local calendar day. Infer a valid
    # arrival date, rather than mistakenly rejecting a real overnight flight.
    if arr and len(str(arr).strip()) <= 8 and flight_date is not None:
        candidates=[end+timedelta(days=n) for n in (-1,0,1,2)]
        valid=[x for x in candidates if 20 <= (x.astimezone(timezone.utc)-start.astimezone(timezone.utc)).total_seconds()/60 <= 1100]
        if not valid:
            return None
        end=min(valid,key=lambda x:(x.astimezone(timezone.utc)-start.astimezone(timezone.utc)).total_seconds())
    duration=(end.astimezone(timezone.utc)-start.astimezone(timezone.utc)).total_seconds()/60
    if not 20<=duration<=1100:
        return None
    return start,end


def _format_record(number, airline_code, origin, dest, dep, arr, source, allowed_routes,
                   airport_info, dep_ts=None, arr_ts=None, flight_date=None):
    airline=CARRIER_IATA.get(str(airline_code or '').upper().strip())
    origin=str(origin or '').upper().strip()
    dest=str(dest or '').upper().strip()
    if not airline or (airline, origin, dest) not in allowed_routes or not number:
        return None
    times=_resolve_times(dep,arr,origin,dest,airport_info,dep_ts,arr_ts,flight_date)
    if not times:
        return None
    return ScheduledFlight(number=str(number).upper().strip(),airline=airline,
                           origin=origin,dest=dest,departure=times[0],arrival=times[1],source=source)


def parse_airlabs(payload, airport, allowed_routes, airport_info, now=None, search_side="departure"):
    """Only provider-supplied schedule records qualify; no static mock fallback."""
    now=now or datetime.now(timezone.utc)
    if payload.get('error'):
        raise ScheduleError(str(payload['error']))
    out=[]
    for r in (payload.get('response') or []):
        if str(r.get('status') or '').lower() in ('cancelled','canceled','diverted'):
            continue
        if str(r.get('dep_iata' if search_side=='departure' else 'arr_iata','')).upper() != airport:
            continue
        rec=_format_record(
            r.get('flight_iata'),r.get('airline_iata'),r.get('dep_iata'),r.get('arr_iata'),
            r.get('dep_time'),r.get('arr_time'),'AirLabs',allowed_routes,airport_info,
            r.get('dep_time_ts'),r.get('arr_time_ts'))
        if rec and 0 <= ((rec.departure if search_side=='departure' else rec.arrival).astimezone(timezone.utc)-now).total_seconds() <= 10*3600:
            out.append(rec)
    return sorted(set(out),key=lambda r:r.departure)


def parse_aviationstack(payload, airport, requested_date, allowed_routes, airport_info, search_side="departure"):
    if payload.get('error'):
        raise ScheduleError(str(payload['error']))
    out=[]
    for r in (payload.get('data') or []):
        dep,arr=r.get('departure') or {},r.get('arrival') or {}
        airline,flight=r.get('airline') or {},r.get('flight') or {}
        side = dep if search_side=='departure' else arr
        if side.get('iataCode')!=airport:
            continue
        # For an arrival-board query, an overnight flight can depart the
        # PREVIOUS calendar day. When provider sends HH:MM only, try dates
        # around the requested arrival date and keep the first valid match.
        candidate_departure_dates = ((requested_date-timedelta(days=1),requested_date,requested_date+timedelta(days=1))
                                     if search_side=='arrival' else (requested_date,))
        for dep_date in candidate_departure_dates:
            rec=_format_record(
                flight.get('iataNumber') or f"{airline.get('iataCode','')}{flight.get('number','')}",
                airline.get('iataCode'),dep.get('iataCode'),arr.get('iataCode'),
                dep.get('scheduledTime'),arr.get('scheduledTime'),'Aviationstack',
                allowed_routes,airport_info,flight_date=dep_date)
            if rec and (rec.departure if search_side=='departure' else rec.arrival).date()==requested_date:
                out.append(rec)
                break
    return sorted(set(out),key=lambda r:r.departure)


def fetch_verified_flights(airport,flight_date,allowed_routes,airport_info,airlabs_key='',aviationstack_key='',
                           today=None, search_side='departure'):
    """Fetch only real-provider records; callers never create synthetic flights.

    search_side=arrival searches arrival boards for pickup users.
    """
    if search_side not in ('departure','arrival'):
        raise ValueError('Invalid flight search side')
    today=today or datetime.now(ZoneInfo(airport_info.get(airport,{}).get('timezone') or 'UTC')).date()
    if flight_date<today:
        raise ScheduleError('Choose today or a future date.')
    if today <= flight_date <= today+timedelta(days=1) and airlabs_key:
        params={'api_key':airlabs_key,'limit':50,
                ('dep_iata' if search_side=='departure' else 'arr_iata'):airport}
        response=requests.get('https://airlabs.co/api/v9/schedules',params=params,timeout=20)
        response.raise_for_status()
        results=parse_airlabs(response.json(),airport,allowed_routes,airport_info,
                              search_side=search_side)
        # Respect the flight date and timezone of the selected airport.
        results=[f for f in results if (f.departure if search_side=='departure' else f.arrival).date()==flight_date]
        if results or not aviationstack_key:
            return results,'AirLabs · next 10 hours · incomplete airport coverage possible'
    if flight_date==today and not airlabs_key:
        raise ScheduleError('Set AIRLABS_API_KEY in Streamlit Secrets to search actual flights today.')
    if flight_date > today+timedelta(days=365):
        raise ScheduleError('Provider schedules currently cover dates up to about one year ahead.')
    if not aviationstack_key:
        raise ScheduleError('Flights on future dates require an Aviationstack paid-plan key. No flights have been invented.')
    response=requests.get('https://api.aviationstack.com/v1/flightsFuture',params={
        'access_key':aviationstack_key,'iataCode':airport,'type':search_side,
        'date':flight_date.isoformat()},timeout=25)
    response.raise_for_status()
    results=parse_aviationstack(response.json(),airport,flight_date,allowed_routes,airport_info,
                                search_side=search_side)
    return results,'Aviationstack · scheduled flight data · coverage varies by airport'
