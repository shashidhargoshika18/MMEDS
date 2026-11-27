import streamlit as st
from mmeds.inference import (
    predict_text, predict_image, predict_audio, ModelLoadError
)

st.set_page_config(
    page_title="MMEDS | Multi-Modal Emotion Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main .block-container {max-width: 1120px; padding-top: 2rem;}
    .hero {padding: 1.5rem 1.7rem; border: 1px solid rgba(128,128,128,.25);
           border-radius: 18px; margin-bottom: 1.2rem;}
    .muted {color: #888; font-size: .92rem;}
    div[data-testid="stMetric"] {background: rgba(128,128,128,.08);
        border: 1px solid rgba(128,128,128,.18); padding: 12px; border-radius: 12px;}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.title("🧠 MMEDS")
    st.caption("Multi-Modal Emotion Detection System")
    st.divider()
    st.markdown("**Available modules**")
    st.markdown("- Text emotion analysis\n- Facial expression analysis\n- Speech emotion analysis")
    st.divider()
    st.caption("Models are downloaded from Hugging Face the first time each module is used.")
    st.caption("Inputs are processed locally by this app after model download; no user account is required.")

st.markdown("""
<div class="hero">
  <h1>Understand emotion across modalities.</h1>
  <p class="muted">Analyze text, facial images, and speech using three independent
  pre-trained deep-learning pipelines.</p>
</div>
""", unsafe_allow_html=True)

st.warning(
    "Emotion predictions are estimates from learned patterns, not reliable facts about a person's "
    "internal state. Do not use this demo for diagnosis, hiring, surveillance, or other high-stakes decisions."
)

text_tab, image_tab, audio_tab, about_tab = st.tabs(
    ["✍️ Text", "🖼️ Image", "🎙️ Audio", "ℹ️ About"]
)

def show_predictions(results):
    if not results:
        st.info("The model did not return any predictions.")
        return
    top = results[0]
    st.subheader(f"Top prediction: {top['label'].replace('_', ' ').title()}")
    st.metric("Confidence", f"{top['score'] * 100:.1f}%")
    st.markdown("**Top predictions**")
    for item in results:
        st.write(f"**{item['label'].replace('_', ' ').title()}** — {item['score'] * 100:.1f}%")
        st.progress(min(max(float(item["score"]), 0.0), 1.0))

with text_tab:
    st.subheader("Text emotion detection")
    st.caption("Model: j-hartmann/emotion-english-distilroberta-base")
    text_input = st.text_area(
        "Enter a sentence",
        placeholder="Example: I am feeling really happy about today.",
        height=130,
        max_chars=3000,
    )
    if st.button("Analyze text", type="primary", key="analyze_text"):
        if not text_input.strip():
            st.warning("Enter some text first.")
        else:
            with st.spinner("Loading text model and analyzing..."):
                try:
                    show_predictions(predict_text(text_input))
                except ModelLoadError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Text analysis failed: {exc}")

with image_tab:
    st.subheader("Facial expression analysis")
    st.caption("Model: trpakov/vit-face-expression")
    image_file = st.file_uploader(
        "Upload a face image", type=["jpg", "jpeg", "png"], key="image_upload"
    )
    if image_file:
        st.image(image_file, caption="Uploaded image", use_container_width=True)
    if st.button("Analyze image", type="primary", key="analyze_image"):
        if image_file is None:
            st.warning("Upload an image first.")
        else:
            with st.spinner("Loading image model and analyzing..."):
                try:
                    show_predictions(predict_image(image_file.getvalue()))
                except ModelLoadError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Image analysis failed: {exc}")

with audio_tab:
    st.subheader("Speech emotion analysis")
    st.caption("Model: superb/wav2vec2-base-superb-er")
    audio_file = st.file_uploader(
        "Upload speech audio", type=["wav", "flac", "ogg", "mp3"], key="audio_upload"
    )
    if audio_file:
        st.audio(audio_file)
    if st.button("Analyze audio", type="primary", key="analyze_audio"):
        if audio_file is None:
            st.warning("Upload an audio file first.")
        else:
            with st.spinner("Loading audio model and analyzing..."):
                try:
                    show_predictions(predict_audio(audio_file.getvalue()))
                except ModelLoadError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Audio analysis failed: {exc}")

with about_tab:
    st.subheader("Project overview")
    st.write(
        "MMEDS is a modular demonstration of emotion classification from three input types. "
        "Each input is processed by its own pre-trained model."
    )
    st.markdown("""
    | Modality | Model |
    |---|---|
    | Text | `j-hartmann/emotion-english-distilroberta-base` |
    | Image | `trpakov/vit-face-expression` |
    | Audio | `superb/wav2vec2-base-superb-er` |
    """)
    st.info(
        "This initial implementation runs each modality independently. It does not combine "
        "the three outputs into a fused prediction. The report's 87.6% figure is not presented "
        "as a verified application-wide accuracy because the report does not provide a complete "
        "reproducible evaluation for all three models."
    )
    st.markdown("**Privacy:** Uploaded content is processed by the running application. "
                "If deployed on a public server, files and model inputs pass through that server.")
