# ✨  Emotion Detection AI

A real-time **Kannada–English code-mixed (Kanglish)** emotion detection and empathetic conversational AI web app. It analyzes user messages across three tasks simultaneously—**Sentiment**, **Emotion**, and **Intent**—using a fine-tuned **XLM-RoBERTa** model, then generates natural, friendly Mysuru/Bengaluru-style Kanglish replies via **Groq**.

🔗 **Live Demo:** [Kanglish Emotion AI on Streamlit Cloud](https://multimodalemotiondetectiongit-bjm9brygiq7abbut7sf5ql.streamlit.app/)  
🤗 **Model Weights:** [AnanyaShasthry/EmotionDetection](https://huggingface.co/AnanyaShasthry/EmotionDetection) (`best_multitask_model (4).pt`)

---

## Key Features

- **Multi-Task Kanglish Understanding:** Predicts three labels in a single forward pass with live confidence scores:
  - **Sentiment:** Positive, Negative, Neutral
  - **Emotion:** Happy, Sad, Angry, Fear, Disgust, Surprise, Neutral
  - **Intent:** Emotional support, Advice seeking, Information seeking, Practical help, Sharing experience, Complaining, Casual conversation
- **Natural Code-Mixed Replies:** Uses a few-shot prompted Groq LLM (`openai/gpt-oss-120b` with automatic model fallback via `client.models.list()`) tailored to spoken Kannada–English SOV word order and casual friend tone.
- **Glassmorphism Dark UI:** Built with Streamlit featuring a live side-by-side Emotion Analysis card with confidence bars, pill badges, and conversation memory.
- **Low-RAM Cloud Deployment:** Engineered to run reliably within Streamlit Community Cloud's free-tier CPU memory limits.

---

## Architecture & Pipeline

```text
User Kanglish Message
        │
        ▼
XLM-RoBERTa Tokenizer (max_length=128)
        │
        ▼
MultiTaskKanglishModel (xlm-roberta-base encoder + masked mean pooling)
   ├── Sentiment Head (3 classes)
   ├── Emotion Head   (7 classes)
   └── Intent Head    (7 classes)
        │
        ▼
Groq Chat API (few-shot Kanglish system prompt + predicted context hints + last 6 messages)
        │
        ▼
Streamlit UI (Chat Interface + Live Confidence Analytics Panel)
