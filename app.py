
import streamlit as st
import pandas as pd
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import pickle
import tempfile
import os

# ── Load model and scaler from saved pkl files ────────────────
# cache_resource ensures model is loaded only once per session
# not reloaded on every user interaction
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    return model, scaler

# ── Feature extraction — identical to training pipeline ───────
# Must be exactly the same as notebook to get valid predictions
def extract_features(audio_path):
    y, sr = librosa.load(audio_path, sr=16000)
    features = {}

    # MFCCs — 26 features (mean + std for 13 coefficients)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    for i in range(13):
        features[f"mfcc_{i}_mean"] = float(np.mean(mfccs[i]))
        features[f"mfcc_{i}_std"]  = float(np.std(mfccs[i]))

    # Spectral features — 3 features
    features["spectral_centroid_mean"]  = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
    features["spectral_rolloff_mean"]   = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)))
    features["spectral_bandwidth_mean"] = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)))

    # Zero Crossing Rate — 2 features
    zcr = librosa.feature.zero_crossing_rate(y)
    features["zcr_mean"] = float(np.mean(zcr))
    features["zcr_std"]  = float(np.std(zcr))

    # RMS Energy — 2 features
    rms = librosa.feature.rms(y=y)
    features["rms_mean"] = float(np.mean(rms))
    features["rms_std"]  = float(np.std(rms))

    # Tempo — 1 feature
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    features["tempo"] = float(tempo)

    # Mel Spectrogram stats — 2 features
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=40)
    features["mel_mean"] = float(np.mean(mel))
    features["mel_std"]  = float(np.std(mel))

    # Duration and speech ratio — 2 features
    features["duration"] = float(len(y) / sr)
    intervals = librosa.effects.split(y, top_db=30)
    speech_samples = sum(e - s for s, e in intervals)
    features["speech_ratio"] = float(speech_samples / max(len(y), 1))
    return features, y, sr

# ── Map score to human readable label and color ───────────────
def get_label(score):
    if score < 1.5:   return "Very Poor",  "🔴"
    elif score < 2.5: return "Poor",       "🟠"
    elif score < 3.5: return "Average",    "🟡"
    elif score < 4.5: return "Good",       "🟢"
    else:             return "Excellent",  "🏆"

# ── Score descriptions from competition rubric ────────────────
descriptions = {
    1: "Struggles with sentence structure. Limited grammatical control.",
    2: "Limited understanding of syntax. Consistent basic mistakes.",
    3: "Decent grasp but makes errors in grammar or syntax.",
    4: "Strong understanding of grammar. Occasional minor errors.",
    5: "High grammatical accuracy. Handles complex structures excellently."
}

# ── Page configuration ────────────────────────────────────────
st.set_page_config(page_title="Grammar Scorer", page_icon="🎙️", layout="wide")

# ── App header ────────────────────────────────────────────────
st.title("🎙️ Audio Grammar Scoring Engine")
st.markdown("Upload a **.wav** audio file to get a **grammar score from 1 to 5**")
st.divider()

# ── Two tabs for single and batch scoring ─────────────────────
tab1, tab2 = st.tabs(["🎤 Single Audio", "📂 Batch Scoring"])

# ════════════════════════════════════════════════
# TAB 1: Single Audio Scoring
# ════════════════════════════════════════════════
with tab1:
    uploaded = st.file_uploader("Upload a WAV file", type=["wav"])
    if uploaded:
        st.audio(uploaded, format="audio/wav")
        if st.button("🔍 Analyze Grammar", type="primary"):
            model, scaler = load_model()
            with st.spinner("Analyzing audio..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                    tmp.write(uploaded.getvalue())
                    tmp_path = tmp.name
                features, y, sr = extract_features(tmp_path)
                os.unlink(tmp_path)
                feat_sc = scaler.transform(pd.DataFrame([features]))
                score   = float(np.clip(model.predict(feat_sc)[0], 1, 5))
                label, emoji = get_label(score)

                
            # ── Display results ───────────────────────────────
            st.divider()

            # Four metric cards
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("🎯 Score",     f"{score:.2f} / 5.0")
            col2.metric("📊 Grade",     label)
            col3.metric("⏱️ Duration",  f"{features['duration']:.1f}s")
            col4.metric("🗣️ Speech %",  f"{features['speech_ratio']:.0%}")

            # Score progress bar
            st.divider()
            st.markdown(f"### {emoji} Grammar Level: **{label}**")
            st.progress(score / 5.0)

            # Rubric description for predicted score
            st.info(f"**Score {round(score)} — {label}:** {descriptions[round(score)]}")

            # ── Audio visualizations ──────────────────────────
            st.divider()
            st.subheader("🔊 Audio Visualizations")
            fig, axes = plt.subplots(1, 2, figsize=(12, 3))

            # Waveform — shows amplitude over time
            librosa.display.waveshow(y, sr=sr, ax=axes[0], color="steelblue")
            axes[0].set_title("Waveform")

            # Mel Spectrogram — shows frequency content over time
            mel    = librosa.feature.melspectrogram(y=y, sr=sr)
            mel_db = librosa.power_to_db(mel, ref=np.max)
            img = librosa.display.specshow(mel_db, sr=sr, x_axis="time", y_axis="mel", ax=axes[1])
            axes[1].set_title("Mel Spectrogram")
            fig.colorbar(img, ax=axes[1], format="%+2.0f dB")
            plt.tight_layout()
            st.pyplot(fig)

            # ── Key feature metrics ───────────────────────────
            st.divider()
            st.subheader("📈 Key Audio Features")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Tempo",          f"{features['tempo']:.0f} BPM")
            c2.metric("RMS Energy",     f"{features['rms_mean']:.4f}")
            c3.metric("Spectral Cent.", f"{features['spectral_centroid_mean']:.0f} Hz")
            c4.metric("ZCR Mean",       f"{features['zcr_mean']:.4f}")

# ════════════════════════════════════════════════
# TAB 2: Batch Scoring
# ════════════════════════════════════════════════
with tab2:
    st.subheader("Upload multiple WAV files and score them all at once")
    files = st.file_uploader("Upload WAV files", type=["wav"], accept_multiple_files=True)
    if files:
        st.info(f"📁 {len(files)} files ready")
        if st.button("🔍 Score All Files", type="primary"):
            model, scaler = load_model()
            results = []
            bar = st.progress(0)
            for i, file in enumerate(files):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                    tmp.write(file.getvalue())
                    tmp_path = tmp.name
                try:
                    features, _, _ = extract_features(tmp_path)
                    feat_sc = scaler.transform(pd.DataFrame([features]))
                    score   = float(np.clip(model.predict(feat_sc)[0], 1, 5))
                    label, emoji = get_label(score)
                    results.append({"Filename": file.name, "Score": round(score, 2),
                                    "Grade": f"{emoji} {label}", "Duration": f"{features['duration']:.1f}s"})
                except Exception as e:
                    results.append({"Filename": file.name, "Score": "Error", "Grade": str(e), "Duration": "-"})
                finally:
                    os.unlink(tmp_path)
                bar.progress((i + 1) / len(files))

            st.divider()
            df = pd.DataFrame(results)
            st.dataframe(df, use_container_width=True)

            numeric = df[df["Score"] != "Error"]["Score"].astype(float)
            if len(numeric) > 0:
                c1, c2, c3 = st.columns(3)
                c1.metric("Average Score", f"{numeric.mean():.2f}")
                c2.metric("Highest",       f"{numeric.max():.2f}")
                c3.metric("Lowest",        f"{numeric.min():.2f}")

                fig, ax = plt.subplots(figsize=(8, 3))
                ax.hist(numeric, bins=10, color="steelblue", edgecolor="black")
                ax.set_title("Score Distribution")
                ax.set_xlabel("Grammar Score")
                st.pyplot(fig)

            st.download_button("⬇️ Download Results CSV",
                               df.to_csv(index=False), "results.csv", "text/csv")

st.divider()
st.caption("Grammar Scoring | Random Forest + librosa")
