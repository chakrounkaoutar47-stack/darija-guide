"""Outils externes : météo + géolocalisation (Open-Meteo, gratuit, sans clé API)."""
import requests

SOURCE = {"name": "Open-Meteo (temps réel)", "url": "https://open-meteo.com"}

WMO = {
    0: ("☀️", "Ciel dégagé"), 1: ("🌤️", "Plutôt dégagé"), 2: ("⛅", "Partiellement nuageux"), 3: ("☁️", "Couvert"),
    45: ("🌫️", "Brouillard"), 48: ("🌫️", "Brouillard"), 51: ("🌦️", "Bruine légère"), 53: ("🌦️", "Bruine"),
    55: ("🌧️", "Bruine forte"), 61: ("🌦️", "Pluie légère"), 63: ("🌧️", "Pluie"), 65: ("🌧️", "Forte pluie"),
    71: ("🌨️", "Neige légère"), 73: ("🌨️", "Neige"), 75: ("❄️", "Forte neige"),
    80: ("🌦️", "Averses"), 81: ("🌧️", "Averses"), 82: ("⛈️", "Fortes averses"),
    95: ("⛈️", "Orage"), 96: ("⛈️", "Orage avec grêle"), 99: ("⛈️", "Orage avec grêle"),
}
JOURS = ["Lun", "Mar", "Mer", "Jeu", "Ven", "Sam", "Dim"]


def geocode(city: str):
    r = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1, "language": "fr", "countryCode": "MA"},
        timeout=10,
    )
    r.raise_for_status()
    res = r.json().get("results")
    if not res:
        return None
    return res[0]["name"], res[0]["latitude"], res[0]["longitude"]


def weather(city: str, days: int = 3) -> dict:
    """Météo réelle pour une ville marocaine, sous forme structurée."""
    from datetime import date

    loc = geocode(city)
    if not loc:
        raise ValueError(f"Ville introuvable : {city}")
    name, lat, lon = loc
    r = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat, "longitude": lon, "timezone": "Africa/Casablanca", "forecast_days": days,
            "current": "temperature_2m,weather_code",
            "daily": "temperature_2m_max,temperature_2m_min,weather_code,precipitation_probability_max",
        },
        timeout=10,
    )
    r.raise_for_status()
    d = r.json()
    icon, desc = WMO.get(d["current"]["weather_code"], ("🌡️", "—"))
    daily = d["daily"]
    out_days = []
    for i, day in enumerate(daily["time"]):
        di, dd = WMO.get(daily["weather_code"][i], ("🌡️", "—"))
        out_days.append({
            "date": day,
            "label": JOURS[date.fromisoformat(day).weekday()] + " " + day[8:10] + "/" + day[5:7],
            "icon": di, "desc": dd,
            "min": round(daily["temperature_2m_min"][i]), "max": round(daily["temperature_2m_max"][i]),
            "rain": daily["precipitation_probability_max"][i],
        })
    return {
        "city": name,
        "now": {"temp": round(d["current"]["temperature_2m"]), "icon": icon, "desc": desc},
        "days": out_days,
    }


def weather_text(w: dict) -> str:
    """Résumé texte pour le LLM."""
    lines = [f"{w['city']} maintenant : {w['now']['temp']} °C, {w['now']['desc']}"]
    lines += [f"{d['label']} : {d['min']}–{d['max']} °C, {d['desc']}, pluie {d['rain']} %" for d in w["days"]]
    return "\n".join(lines)
