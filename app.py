import gc
import os
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel, AutoConfig
from huggingface_hub import hf_hub_download
from groq import Groq

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Kanglish Emotion AI",
    page_icon="✨",
    layout="wide",
)

# ── Glassmorphism Dark CSS ─────────────────────────────────────────────────────
st.markdown("""
<style>
.stApp {
    background: radial-gradient(circle at top left, #1e1b4b 0%, #0f172a 45%, #020617 100%);
    color: #f1f5f9;
}
.hero-box {
    background: linear-gradient(135deg, rgba(99,102,241,0.2), rgba(236,72,153,0.14));
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 18px;
    padding: 18px 24px;
    margin-bottom: 16px;
}
.hero-title {
    font-size: 28px;
    font-weight: 700;
    margin: 0;
    background: linear-gradient(90deg, #a5b4fc, #f472b6, #38bdf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-sub { color: #cbd5e1; font-size: 14px; margin-top: 4px; }
.stat-card {
    background: rgba(15, 23, 42, 0.75);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 18px;
    padding: 20px;
}
.stat-title { font-size: 11px; letter-spacing: 1.4px; font-weight: 700; color: #94a3b8; margin-bottom: 14px; }
.metric-row { margin-bottom: 16px; }
.metric-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; font-size: 13px; color: #e2e8f0; }
.pill { padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; }
.bar-bg { width: 100%; height: 7px; background: rgba(255,255,255,0.08); border-radius: 999px; overflow: hidden; }
.bar-fill { height: 100%; border-radius: 999px; }
.conf-label { font-size: 11px; color: #94a3b8; margin-top: 4px; text-align: right; }
</style>
""", unsafe_allow_html=True)

# ── Constants ──────────────────────────────────────────────────────────────────
MODEL_NAME = "xlm-roberta-base"
HF_REPO_ID = "AnanyaShasthry/EmotionDetection"
SENTIMENTS = ["Positive", "Negative", "Neutral"]
EMOTIONS   = ["Happy", "Sad", "Angry", "Fear", "Disgust", "Surprise", "Neutral"]
INTENTS    = [
    "Emotional support", "Advice seeking", "Information seeking",
    "Practical help", "Sharing experience", "Complaining", "Casual conversation"
]
SENT_COLORS = {"Positive": "#10b981", "Negative": "#ef4444", "Neutral": "#64748b"}
EMO_EMOJI   = {
    "Happy": "😄", "Sad": "😢", "Angry": "😠", "Fear": "😨",
    "Disgust": "😒", "Surprise": "😲", "Neutral": "😐"
}

SYSTEM_PROMPT = """You are a close, warm friend from Mysuru/Bengaluru texting on WhatsApp in natural Kanglish (Romanized Kannada + English).

VIBE & RULES:
- Reply like a real friend—casual, warm, witty, supportive. Never sound like a therapist, chatbot, or formal translator.
- Read the user's ACTUAL message first. If the context tags disagree with the user's vibe (e.g., user is happy/joking or sad/scared), ignore the wrong tag.
- Use natural Kannada SOV word order:
  WRONG: "feel better aagutte", "take rest maadu", "feel sad agtide"
  RIGHT: "better feel aagutte", "rest togo", "bejaar agtide"
- Use everyday spoken Kannada naturally: "ayyo", "guru", "machaa", "chill maadi", "tension tagobeda", "sakkath", "en aaytu", "bidu", "beda bidu", "swalpa".
- Keep it to 1–2 short, punchy sentences. Never mention tags or labels.

EXAMPLES:
User: "nanige full kushi agthidde"
You: "Sakkath news guru! En special ivattu? Treat kodu matte!"

User: "ivattu tumba bejaar agtide, I don't know what to do"
You: "Ayyo, en aaytu? Tension tagobeda, naanu idini—hela, manasu halka aagutte."

User: "interview bagge tumba bhaya agtide, any tips?"
You: "Chill maadi, bhaya natural. Just nim main projects na confident aagi explain maadu, you got this!"

User: "Bengaluru traffic tumba worst ide guru!"
You: "Uff Silk Board or ORR na? Earphones haakond songs kelu, bere option illa guru!"

User: "exam chennagi bardilla, full tension"
You: "Ayyo beda bidu, mughitu alva. Next paper mele focus maadu, idu manage aagutte!"
"""

# ── Load Model (cached, low-RAM AutoConfig init) ──────────────────────────────
class MultiTaskKanglishModel(nn.Module):
    def __init__(self, model_name, n_sent=3, n_emo=7, n_int=7):
        super().__init__()
        config = AutoConfig.from_pretrained(model_name)
        self.encoder = AutoModel.from_config(config)
        hidden = config.hidden_size
        self.drop = nn.Dropout(0.2)
        self.sent_head = nn.Linear(hidden, n_sent)
        self.emo_head  = nn.Linear(hidden, n_emo)
        self.int_head  = nn.Linear(hidden, n_int)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        h = self.drop(pooled)
        return self.sent_head(h), self.emo_head(h), self.int_head(h)

@st.cache_resource
def load_assets():
    device = torch.device("cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    ckpt_path = hf_hub_download(repo_id=HF_REPO_ID, filename="best_multitask_model (4).pt")
    model = MultiTaskKanglishModel(MODEL_NAME, len(SENTIMENTS), len(EMOTIONS), len(INTENTS))
    state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    del state_dict
    gc.collect()
    model.eval()
    return tokenizer, model, device

@st.cache_resource
def get_groq_client():
    raw_key = st.secrets.get("GROQ_API_KEY", os.environ.get("GROQ_API_KEY", ""))
    api_key = str(raw_key).strip().strip('"').strip("'")
    if not api_key:
        st.error("GROQ_API_KEY is missing in Streamlit Secrets.")
        st.stop()
    return Groq(api_key=api_key, timeout=30.0)

@st.cache_resource
def get_active_groq_model(_client):
    preferred = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]
    try:
        available = [m.id for m in _client.models.list().data]
        for m in preferred:
            if m in available:
                return m
        for m in available:
            if not any(skip in m.lower() for skip in ("whisper", "guard", "tts", "embed", "safeguard")):
                return m
    except Exception:
        pass
    return "openai/gpt-oss-120b"

def predict_tags(text, tokenizer, model, device):
    enc = tokenizer(text, truncation=True, padding="max_length", max_length=128, return_tensors="pt")
    with torch.no_grad():
        ls, le, li = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
        ps, pe, pi = F.softmax(ls, dim=1)[0], F.softmax(le, dim=1)[0], F.softmax(li, dim=1)[0]
    si, ei, ii = ps.argmax().item(), pe.argmax().item(), pi.argmax().item()
    return {
        "sentiment": SENTIMENTS[si], "s_conf": float(ps[si] * 100),
        "emotion": EMOTIONS[ei],     "e_conf": float(pe[ei] * 100),
        "intent": INTENTS[ii],       "i_conf": float(pi[ii] * 100),
    }

def generate_reply(user_text, data, history, client):
    model_id = get_active_groq_model(client)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history[-6:])
    messages.append({
        "role": "user",
        "content": (
            f"{user_text}\n"
            f"[Hint -> Sentiment: {data['sentiment']}, Emotion: {data['emotion']}, Intent: {data['intent']}]"
        )
    })
    kwargs = {
        "model": model_id,
        "messages": messages,
        "temperature": 0.85,
        "max_tokens": 250,
    }
    if "gpt-oss" in model_id:
        kwargs["reasoning_effort"] = "low"
    resp = client.chat.completions.create(**kwargs)
    return resp.choices[0].message.content.strip()

def render_analytics_html(data):
    if not data:
        return (
            "<div class='stat-card'>"
            "<div class='stat-title'>LIVE EMOTION ANALYSIS</div>"
            "<p style='color:#94a3b8;font-size:13px;'>Send a Kanglish message to see real-time <b>Sentiment</b>, <b>Emotion</b> & <b>Intent</b> scores.</p>"
            "</div>"
        )
    sc = SENT_COLORS.get(data["sentiment"], "#6366f1")
    ei = EMO_EMOJI.get(data["emotion"], "✨")
    return (
        "<div class='stat-card'>"
        "<div class='stat-title'>LIVE EMOTION ANALYSIS</div>"
        f"<div class='metric-row'><div class='metric-head'><span>Sentiment</span><span class='pill' style='background:{sc}22;color:{sc};border:1px solid {sc}55;'>{data['sentiment']}</span></div>"
        f"<div class='bar-bg'><div class='bar-fill' style='width:{data['s_conf']:.1f}%;background:{sc};'></div></div><div class='conf-label'>{data['s_conf']:.1f}% confidence</div></div>"
        f"<div class='metric-row'><div class='metric-head'><span>Emotion</span><span class='pill' style='background:#8b5cf622;color:#c4b5fd;border:1px solid #8b5cf655;'>{ei} {data['emotion']}</span></div>"
        f"<div class='bar-bg'><div class='bar-fill' style='width:{data['e_conf']:.1f}%;background:linear-gradient(90deg,#8b5cf6,#ec4899);'></div></div><div class='conf-label'>{data['e_conf']:.1f}% confidence</div></div>"
        f"<div class='metric-row'><div class='metric-head'><span>Intent</span><span class='pill' style='background:#0ea5e922;color:#7dd3fc;border:1px solid #0ea5e955;'>🎯 {data['intent']}</span></div>"
        f"<div class='bar-bg'><div class='bar-fill' style='width:{data['i_conf']:.1f}%;background:linear-gradient(90deg,#0ea5e9,#22d3ee);'></div></div><div class='conf-label'>{data['i_conf']:.1f}% confidence</div></div>"
        "</div>"
    )

# ── Session State ──────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_analysis" not in st.session_state:
    st.session_state.last_analysis = None

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown(
    "<div class='hero-box'>"
    "<div class='hero-title'>✨ Kanglish Emotion AI</div>"
    "<div class='hero-sub'>Real-time Kannada–English code-mixed emotion detection & empathetic friend powered by <b>XLM-RoBERTa</b> + <b>Groq</b></div>"
    "</div>",
    unsafe_allow_html=True,
)

# ── Main Layout ────────────────────────────────────────────────────────────────
chat_col, stats_col = st.columns([7, 3])

with stats_col:
    st.markdown(render_analytics_html(st.session_state.last_analysis), unsafe_allow_html=True)
    if st.button("🗑 Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_analysis = None
        st.rerun()

with chat_col:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("Type in Kanglish (e.g., nanige full kushi agthidde)...")
    if user_input:
        tokenizer, model, device = load_assets()
        groq_client = get_groq_client()

        with st.chat_message("user"):
            st.markdown(user_input)

        with st.spinner("Thinking..."):
            data = predict_tags(user_input, tokenizer, model, device)
            reply = generate_reply(user_input, data, st.session_state.messages, groq_client)

        st.session_state.messages.append({"role": "user", "content": user_input})
        st.session_state.messages.append({"role": "assistant", "content": reply})
        st.session_state.last_analysis = data
        st.rerun()