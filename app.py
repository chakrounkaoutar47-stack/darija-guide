"""Darija Guide — démo Streamlit : question (texte / voix / photo) → agent LangGraph → réponse."""
import hashlib
import os
import re
from datetime import datetime

import streamlit as st

from core.agent import build_agent
from core.models import PROVIDERS, Models
from core.rag import KnowledgeBase, PhraseBook

st.set_page_config(page_title="Darija Guide", page_icon="🇲🇦", layout="centered")

st.markdown("""
<style>
.dz-latin  {font-size: 1.45rem; font-weight: 700; line-height: 1.3;}
.dz-arabic {font-size: 1.45rem; direction: rtl; unicode-bidi: plaintext; line-height: 1.6;}
.dz-mean   {opacity: .75; font-size: .95rem;}
.dz-num    {font-size: 2rem; font-weight: 800; line-height: 1.1;}
.dz-label  {opacity: .75; font-size: .85rem;}
.dz-row {display: grid; grid-template-columns: 1.2fr 1fr 1fr; gap: 12px; padding: 7px 0;
         border-bottom: 1px solid rgba(128,128,128,.2); align-items: center;}
.dz-row .b {font-weight: 700;}
.dz-row .m {opacity: .75; font-style: italic;}
.dz-row .ar {text-align: right; font-size: 1.1rem;}
.dz-brow {display: flex; justify-content: space-between; gap: 16px; padding: 8px 0;
          border-bottom: 1px solid rgba(128,128,128,.2); align-items: center;}
.dz-brow .amt {font-weight: 700; white-space: nowrap;}
</style>
""", unsafe_allow_html=True)

MODULE_LABELS = {
    "translate": "🗣️ Traduction",
    "vision": "📷 Caméra",
    "info": "📚 Infos pratiques",
    "weather": "🌦️ Météo",
    "planner": "🗺️ Itinéraire",
    "events": "🎭 Événements",
    "sos": "🚨 SOS",
    "general": "💬 Assistant",
}

EXAMPLES = [
    "Comment dire « c'est trop cher, baissez le prix » en Darija ?",
    "Chno kat3ni « bslama » ?",
    "Comment prendre un petit taxi à Marrakech ?",
    "Quel temps fait-il à Chefchaouen ?",
    "Planifie-moi 3 jours à Marrakech avec 1500 DH, petit budget",
    "On m'a volé mon téléphone, que faire ?",
    "Quels événements en ce moment à Marrakech ?",
    "Is there a concert in Rabat in January?",
]


def _secret(name: str) -> str:
    """Clé API : secrets.toml (lu même s'il a été enregistré avec un BOM par le Bloc-notes), sinon variable d'env."""
    import tomllib
    from pathlib import Path
    path = Path(__file__).parent / ".streamlit" / "secrets.toml"
    try:
        value = tomllib.loads(path.read_text(encoding="utf-8-sig")).get(name, "")
    except Exception:
        value = ""
    if not value:  # Streamlit Cloud : secrets fournis via st.secrets
        try:
            value = st.secrets.get(name, "")
        except Exception:
            value = ""
    return value or os.getenv(name, "")


# ======================= barre latérale =======================
with st.sidebar:
    st.header("⚙️ Configuration")
    provider = st.radio("Fournisseur des modèles", list(PROVIDERS), horizontal=True)
    cfg = PROVIDERS[provider]
    token = st.text_input("Clé API", value=_secret(cfg["secret"]), type="password",
                          help=cfg["key_help"], key=f"tok_{cfg['secret']}")
    with st.expander("Modèles open source"):
        llm_model = st.text_input("LLM (agent / traduction)", cfg["llm"], key=f"llm_{provider}")
        vision_model = st.text_input("Vision", cfg["vision"], key=f"vis_{provider}")
        stt_model = st.text_input("Speech-to-text", cfg["stt"], key=f"stt_{provider}")
    if st.session_state.get("used_models"):
        st.caption("Modèles utilisés : " + " · ".join(st.session_state.used_models))
    show_debug = st.toggle("Afficher les données de l'agent", value=False)
    st.divider()
    st.subheader("🎙️ Question vocale")
    audio = st.audio_input("Parlez (Darija, français, anglais…)")
    st.divider()
    if st.button("🗑️ Nouvelle conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.caption("Streamlit → Agent LangGraph → STT · LLM · Vision · RAG · Outils")


@st.cache_resource
def get_data():
    return KnowledgeBase(), PhraseBook()


@st.cache_resource
def get_agent(provider, token, llm, vision, stt):
    kb, pb = get_data()
    return build_agent(Models(provider, token, llm, vision, stt), kb, pb)


# ======================= rendus =======================
DODA_URL = "https://github.com/darija-open-dataset/dataset"
DODA_CREDIT = f"Source des phrases : [DODa – Darija Open Dataset]({DODA_URL}) (licence CC BY-NC 4.0)"


def _status(p: dict) -> str:
    return (p.get("source") or {}).get("status", "a_valider")


def phrase_badge(p: dict):
    """Indique d'où vient la phrase : DODa, construite avec DODa, ou à valider."""
    status, refs = _status(p), (p.get("source") or {}).get("refs", [])
    if status == "doda":
        st.markdown(":green[**📚 Phrase trouvée dans DODa**]")
    elif status == "doda_mots":
        st.markdown(":blue[**🧩 Construite avec des mots de DODa** — à faire relire]")
    else:
        st.markdown(":orange[**⚠️ Pas trouvée dans DODa** — à faire valider par un locuteur natif]")
    if refs:
        st.caption("Dans DODa : " + " · ".join(f"« {r['darija']} » = {r['anglais']}" for r in refs))


def phrase_card(p: dict, lang: str = "fr"):
    with st.container(border=True):
        phrase_badge(p)
        st.markdown(f"<div class='dz-latin'>{p['darija']}</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='dz-arabic'>{p['arabic']}</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='dz-mean'>{p['en'] if lang == 'en' else p['fr']}</div>", unsafe_allow_html=True)


def phrase_rows(phrases: list):
    rows = "".join(
        f"<div class='dz-row'><span class='b'>{p['darija']}{' ⚠️' if _status(p) == 'a_valider' else ''}</span>"
        f"<span class='m'>{p['fr']}</span>"
        f"<bdi class='ar' dir='rtl'>{p['arabic']}</bdi></div>"
        for p in phrases if p
    )
    st.markdown(rows, unsafe_allow_html=True)
    st.caption(DODA_CREDIT + (" · ⚠️ = pas trouvée dans DODa, à valider"
                              if any(p and _status(p) == "a_valider" for p in phrases) else ""))


def sources(docs: list):
    links = [f"[{d['source']['name']}]({d['source']['url']})" for d in docs if d and d.get("source")]
    links = list(dict.fromkeys(links))
    if links:
        st.caption("Sources : " + " · ".join(links))


def render_translate(pl: dict):
    if pl.get("direction") == "depuis_darija" and pl.get("meaning"):
        st.markdown(f"**Sens :** {pl['meaning']}")
    if pl.get("phrases"):
        for p in pl["phrases"]:
            phrase_card(p, pl.get("lang", "fr"))
    if pl.get("proposal"):
        pr = pl["proposal"]
        st.markdown(":orange[**⚠️ Proposition de l'IA** — à faire valider par un locuteur natif]")
        with st.container(border=True):
            st.markdown(f"<div class='dz-latin'>{pr.get('arabizi', '')}</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='dz-arabic'>{pr.get('arabe', '')}</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='dz-mean'>{pr.get('sens', '')}</div>", unsafe_allow_html=True)
    if not pl.get("phrases") and not pl.get("proposal") and not pl.get("meaning"):
        st.info("Je n'ai pas trouvé de traduction fiable pour cette phrase.")
    if pl.get("phrases"):
        st.caption(DODA_CREDIT)
    legend = " · ".join(f"{lat} = <bdi dir='rtl'>{ar}</bdi>" for lat, ar in
                         [("3", "ع"), ("7", "ح"), ("9", "ق"), ("5 / kh", "خ"), ("gh", "غ"), ("S", "ص"), ("T", "ط")])
    st.markdown(f"<div style='font-size:0.85rem;opacity:0.7'>Lecture de l'arabizi : {legend}</div>",
                unsafe_allow_html=True)


def render_vision(pl: dict):
    st.markdown(f"#### {pl.get('titre', 'Analyse de la photo')}")
    if pl.get("texte_lu"):
        st.markdown(f"**Texte lu :** {pl['texte_lu']}")
    if pl.get("traduction"):
        st.markdown(f"**Traduction :** {pl['traduction']}")
    if pl.get("explication"):
        st.markdown(pl["explication"])
    if pl.get("prix_visibles"):
        st.markdown(f"**Prix écrits sur l'image :** {pl['prix_visibles']}")
    if pl.get("phrases"):
        st.markdown("**🗣️ Phrases utiles**")
        phrase_rows(pl["phrases"])


def render_info(pl: dict):
    st.markdown(pl["answer"])
    if pl.get("phrases"):
        st.markdown("**🗣️ Phrases utiles**")
        phrase_rows(pl["phrases"])
    sources(pl.get("sources", []))


def render_weather(pl: dict):
    w = pl["weather"]
    st.markdown(f"#### Météo à {w['city']}")
    c1, c2 = st.columns([1, 2])
    c1.metric("Maintenant", f"{w['now']['temp']} °C")
    c2.markdown(f"<div style='font-size:2.2rem'>{w['now']['icon']}</div>{w['now']['desc']}", unsafe_allow_html=True)
    cols = st.columns(len(w["days"]))
    for col, d in zip(cols, w["days"]):
        with col.container(border=True):
            st.markdown(f"**{d['label']}**")
            st.markdown(f"<div style='font-size:1.8rem'>{d['icon']}</div>", unsafe_allow_html=True)
            st.markdown(f"{d['min']}° / **{d['max']}°**")
            st.caption(f"💧 {d['rain']} %")
    if pl.get("advice"):
        st.info(pl["advice"])
    st.caption(f"Source : [{pl['source']['name']}]({pl['source']['url']})")


def render_planner(pl: dict):
    st.markdown(f"#### {pl['title']}")
    for i, d in enumerate(pl["days"], 1):
        with st.container(border=True):
            left, right = st.columns([3, 1])
            left.markdown(f"**Jour {i} · {d['title']}**")
            if d.get("weather"):
                wd = d["weather"]
                right.markdown(f"<div style='text-align:right'>{wd['icon']} {wd['min']}–{wd['max']}°</div>",
                               unsafe_allow_html=True)
            st.markdown(f"🌅 **Matin** — {d['morning']}  \n"
                        f"☀️ **Après-midi** — {d['afternoon']}  \n"
                        f"🌙 **Soir** — {d['evening']}")
            if d.get("phrase"):
                phrase_rows([d["phrase"]])
    if pl.get("budget"):
        render_budget(pl["budget"], pl.get("city", ""))
    if pl.get("tips"):
        st.markdown("**Conseils**")
        for t in pl["tips"]:
            st.markdown(f"- {t}")
    docs = list(pl.get("sources", []))
    if pl.get("weather_source"):
        docs.append({"source": pl["weather_source"]})
    sources(docs)


def render_budget(b: dict, city: str):
    with st.container(border=True):
        st.markdown(f"**💰 Budget estimé · {b['level']} · 1 personne · {b['days']} jours**")
        st.markdown(f"<div class='dz-num'>{b['total_min']:,} – {b['total_max']:,} MAD</div>".replace(",", " ")
                    + f"<div class='dz-label'>≈ {b['eur_min']} – {b['eur_max']} € · hors vols</div>",
                    unsafe_allow_html=True)
        if b.get("verdict"):
            kind, text = b["verdict"]
            {"ok": st.success, "juste": st.warning, "insuffisant": st.error}[kind](text)
        rows = ""
        for line in b["lines"]:
            amount = "0 MAD" if line["max"] == 0 else (
                f"{line['min']} MAD" if line["min"] == line["max"] else f"{line['min']} – {line['max']} MAD")
            rows += (f"<div class='dz-brow'><div><b>{line['category']}</b><br>"
                     f"<span class='dz-label'>{line['detail']}</span></div><div class='amt'>{amount}</div></div>")
        st.markdown(rows, unsafe_allow_html=True)
        if b.get("unpriced"):
            st.caption("Entrées non chiffrées (pas de prix fiable trouvé) : " + ", ".join(b["unpriced"]))
        city_note = "" if city.lower() == "marrakech" else " Prix relevés à Marrakech : ils peuvent varier ailleurs."
        st.caption(f"Estimation indicative : prix relevés sur le web le {b['checked']}, ils peuvent changer.{city_note}")
        links = [f"[{l['source']['name']}]({l['source']['url']})" for l in b["lines"] if l.get("source")]
        links.append(f"[{b['eur_source']['name']}]({b['eur_source']['url']})")
        st.caption("Sources des prix : " + " · ".join(dict.fromkeys(links)))


def _when(iso: str) -> str:
    d = datetime.fromisoformat(iso)
    return f"{['lun.', 'mar.', 'mer.', 'jeu.', 'ven.', 'sam.', 'dim.'][d.weekday()]} {d:%d/%m/%Y · %H:%M}"


def _plain(text: str) -> str:
    """Texte venu d'un site externe : on neutralise le Markdown."""
    return re.sub(r"([\\`*_{}\[\]()#+!|~$:<>])", r"\\\1", text or "")


def event_card(e: dict):
    with st.container(border=True):
        left, right = st.columns([3, 1])
        left.markdown(f"**{_plain(e['title'])}**")
        if e.get("price") is not None:
            price = "Gratuit" if e["price"] == 0 else f"dès {e['price']:g} MAD"
            right.markdown(f"<div style='text-align:right'><b>{price}</b></div>", unsafe_allow_html=True)
        if e.get("postponed"):
            st.markdown(":orange[**⚠️ Annoncé comme reporté** — vérifiez la date sur le site]")
        if e["permanent"]:
            st.markdown(f"🕒 {_plain(e['schedule']) or 'Horaires sur le site'}")
        else:
            extra = f" _(+ {len(e['dates']) - 5} dates)_" if len(e["dates"]) > 5 else ""
            st.markdown("📅 " + " / ".join(_when(d["start"]) for d in e["dates"][:5]) + extra)
        where = ", ".join(x for x in [e["place"], e["city"]] if x)
        st.caption(f"📍 {_plain(where)} · {e['category']} · [Voir et réserver]({e['url']})")


def render_events(pl: dict):
    st.markdown(f"#### Événements {pl['period']}" + (f" · {pl['city']}" if pl.get("city") else " · Maroc"))
    if pl.get("intro"):
        st.markdown(pl["intro"])
    if not pl["events"]:
        st.info("Aucun événement trouvé pour cette recherche sur Guichet.com.")
        if pl.get("later"):
            st.markdown("**Les prochains**")
    shown = pl["events"] or pl.get("later", [])
    for e in shown[:8]:
        event_card(e)
    if len(shown) > 8:
        with st.expander(f"Voir les {len(shown) - 8} autres événements"):
            for e in shown[8:]:
                event_card(e)
    if pl.get("activities"):
        with st.expander(f"🎈 {len(pl['activities'])} activités proposées toute l'année"):
            for e in pl["activities"]:
                event_card(e)
    if pl["live"]:
        st.caption(f"Lu sur le site le {pl['checked']}. Prix et dates à confirmer sur la page officielle.")
    else:
        st.warning(f"Le site ne répond pas : liste enregistrée le {pl['checked']}, elle peut avoir changé.")
    if pl.get("failed"):
        st.caption("Catégories non lues : " + ", ".join(pl["failed"]))
    sources([pl])


def render_sos(pl: dict):
    st.error("**En cas de danger immédiat, appelez :**")
    cols = st.columns(len(pl["numbers"]))
    for col, (label, num) in zip(cols, pl["numbers"]):
        with col.container(border=True):
            st.markdown(f"<div class='dz-num'>📞 {num}</div><div class='dz-label'>{label}</div>",
                        unsafe_allow_html=True)
    if pl.get("steps"):
        st.markdown("**Que faire**")
        st.markdown("\n".join(f"{i}. {s}" for i, s in enumerate(pl["steps"], 1)))
    st.markdown("**🗣️ Phrases d'urgence**")
    phrase_rows(pl.get("phrases", []))
    sources(pl.get("sources", []))


RENDERERS = {"translate": render_translate, "vision": render_vision, "info": render_info,
             "weather": render_weather, "planner": render_planner, "events": render_events, "sos": render_sos,
             "general": lambda pl: st.markdown(pl["answer"])}


def render(msg):
    if msg["role"] == "user":
        with st.chat_message("user", avatar="🧳"):
            if msg.get("image"):
                st.image(msg["image"], width=260)
            if msg.get("voice"):
                st.caption("🎙️ transcrit par Whisper")
            st.markdown(msg["text"])
        return
    with st.chat_message("assistant", avatar="🇲🇦"):
        if msg.get("error"):
            st.error(msg["error"])
            return
        st.caption(MODULE_LABELS.get(msg["module"], msg["module"]))
        RENDERERS[msg["module"]](msg["payload"])
        if show_debug:
            with st.expander("Données renvoyées par l'agent"):
                st.json(msg["payload"], expanded=False)


# ======================= page =======================
st.title("🇲🇦 Darija Guide")
st.caption("Votre compagnon de voyage au Maroc — écrivez, parlez ou envoyez une photo.")

if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.messages:
    st.markdown("**Essayez :**")
    cols = st.columns(2)
    for i, ex in enumerate(EXAMPLES):
        if cols[i % 2].button(ex, key=f"ex{i}", use_container_width=True):
            st.session_state.pending = ex
            st.rerun()

for m in st.session_state.messages:
    render(m)

prompt = st.chat_input("Votre question… (+ pour joindre une photo de menu, panneau, monument)",
                       accept_file=True, file_type=["jpg", "jpeg", "png", "webp"])

question, image, mime, voice = None, None, None, False
if prompt:
    question = prompt.text or ""
    if prompt.files:
        image, mime = prompt.files[0].getvalue(), prompt.files[0].type
elif st.session_state.get("pending"):
    question = st.session_state.pop("pending")
elif audio is not None:
    audio_bytes = audio.getvalue()
    h = hashlib.md5(audio_bytes).hexdigest()
    if st.session_state.get("last_audio") != h:
        st.session_state.last_audio = h
        if token:
            with st.spinner("Transcription (Whisper)…"):
                try:
                    question = Models(provider, token, llm_model, vision_model, stt_model).transcribe(audio_bytes)
                    voice = True
                except Exception as e:
                    st.error(f"Erreur speech-to-text : {e}")

if question is not None and (question or image):
    if not token:
        st.warning("Ajoutez votre clé API dans la barre latérale (Groq est gratuit : console.groq.com/keys).")
        st.stop()
    user_msg = {"role": "user", "text": question or "_(photo)_", "image": image, "voice": voice}
    st.session_state.messages.append(user_msg)
    render(user_msg)
    with st.chat_message("assistant", avatar="🇲🇦"):
        with st.spinner("L'agent analyse votre demande…"):
            try:
                agent = get_agent(provider, token, llm_model, vision_model, stt_model)
                st.session_state.used_models = agent.models_used
                result = agent.invoke({"question": question, "image": image, "image_mime": mime})
                bot = {"role": "assistant", "module": result["module"], "payload": result["payload"]}
            except Exception as e:
                bot = {"role": "assistant", "error": f"Erreur : {e}"}
    st.session_state.messages.append(bot)
    st.rerun()
