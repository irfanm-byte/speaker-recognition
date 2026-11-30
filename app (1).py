"""
Dashboard Streamlit - Speaker Recognition: MFCC + Dynamic Time Warping (DTW)
Tugas ADS Week 13

Semua angka di bawah diambil dari output notebook
`Tugas_ADS_W13_Speaker_Recognition_MFCC_DTW.ipynb`, sehingga aplikasi ini
tidak membutuhkan upload CSV maupun file audio.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Konfigurasi halaman & tema pastel
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Speaker Recognition MFCC + DTW",
    page_icon="🎙️",
    layout="wide",
)

BASE_DIR = Path(__file__).parent
ASSETS = BASE_DIR / "assets"

PASTEL = {
    "pink": "#FFC8DD",
    "blue": "#BDE0FE",
    "mint": "#C7F0DB",
    "yellow": "#FFEFB5",
    "lavender": "#D8C9F5",
    "peach": "#FFD9C0",
    "text": "#4A4A68",
    "bg": "#FFF9FC",
}
SPEAKER_COLORS = {
    "Speaker0027": PASTEL["pink"],
    "Speaker0041": PASTEL["blue"],
    "Speaker0044": PASTEL["mint"],
    "Speaker0049": PASTEL["yellow"],
}
OK_COLOR, ERR_COLOR = "#A8E6CF", "#FFAAA5"

st.markdown(
    f"""
    <style>
    .stApp {{
        background: linear-gradient(180deg, {PASTEL['bg']} 0%, #F3F8FF 100%);
        color: {PASTEL['text']};
    }}
    h1, h2, h3, h4 {{ color: {PASTEL['text']}; }}
    section[data-testid="stSidebar"] {{
        background: linear-gradient(180deg, #F3EBFF 0%, #E6F4FF 100%);
    }}
    div[data-testid="stMetric"] {{
        background: #FFFFFFCC;
        border-radius: 18px;
        padding: 14px 18px;
        border: 2px solid {PASTEL['lavender']};
        box-shadow: 0 4px 12px rgba(180, 160, 220, 0.18);
    }}
    button[data-baseweb="tab"] {{
        background: #FFFFFF99;
        border-radius: 12px 12px 0 0;
        margin-right: 4px;
        padding: 8px 14px;
    }}
    button[data-baseweb="tab"][aria-selected="true"] {{
        background: {PASTEL['lavender']};
    }}
    .card {{
        border-radius: 18px;
        padding: 16px 20px;
        margin-bottom: 12px;
        color: {PASTEL['text']};
    }}
    .card b {{ color: #3B3B58; }}
    </style>
    """,
    unsafe_allow_html=True,
)


def card(html: str, color: str) -> None:
    """Kotak berwarna pastel untuk teks penting."""
    st.markdown(f'<div class="card" style="background:{color};">{html}</div>', unsafe_allow_html=True)


def style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.6)",
        font=dict(color=PASTEL["text"]),
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


# ---------------------------------------------------------------------------
# DATA HASIL NOTEBOOK (hard-coded dari output sel)
# ---------------------------------------------------------------------------
# Parameter analisis (sel 5, 6, 7)
PARAMS = {
    "Jumlah speaker": 4,
    "Batas ukuran audio": "1 GiB",
    "Durasi dipakai per file": "8 detik pertama",
    "Sampling rate target": "16.000 Hz (mono)",
    "Jumlah koefisien MFCC": 13,
    "n_fft": 1024,
    "hop_length": 512,
    "Bentuk matriks MFCC": "13 x 251",
    "Metrik jarak DTW": "Euclidean (dinormalisasi panjang path)",
    "Rasio data test": "40% per speaker",
    "Random state": 42,
}

# Sel 7 (manifest) dan sel 9 (metadata), digabung dengan sel 15 (split)
speaker_df = pd.DataFrame(
    {
        "Speaker": ["Speaker0027", "Speaker0041", "Speaker0044", "Speaker0049"],
        "Jumlah File": [5, 5, 3, 5],
        "Ukuran (MiB)": [12.618580, 12.618389, 1.061850, 2.289803],
        "Rata-rata Durasi (detik)": [60.000363, 60.000363, 46.484565, 60.077642],
        "Train": [3, 3, 2, 3],
        "Test": [2, 2, 1, 2],
    }
)

# Sel 19: hasil prediksi pada 7 file test (path file tidak ditampilkan penuh di notebook)
results = pd.DataFrame(
    {
        "Data Uji": [f"Test #{i}" for i in range(1, 8)],
        "Aktual": ["Speaker0027", "Speaker0027", "Speaker0041", "Speaker0041",
                   "Speaker0044", "Speaker0049", "Speaker0049"],
        "Prediksi": ["Speaker0044", "Speaker0044", "Speaker0041", "Speaker0041",
                     "Speaker0044", "Speaker0049", "Speaker0049"],
        "Jarak DTW Terbaik": [127.031133, 125.681392, 112.949257, 98.831998,
                              102.874192, 101.646874, 100.783990],
    }
)
results["Benar?"] = results["Aktual"] == results["Prediksi"]
results["Status"] = np.where(results["Benar?"], "✅ Benar", "❌ Salah")

LABELS = sorted(results["Aktual"].unique())


# ---------------------------------------------------------------------------
# Metrik dihitung ulang dari tabel hasil (tanpa sklearn)
# ---------------------------------------------------------------------------
def confusion(df: pd.DataFrame, labels: list[str]) -> np.ndarray:
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    idx = {l: i for i, l in enumerate(labels)}
    for a, p in zip(df["Aktual"], df["Prediksi"]):
        cm[idx[a], idx[p]] += 1
    return cm


def per_class_metrics(cm: np.ndarray, labels: list[str]) -> pd.DataFrame:
    tp = np.diag(cm).astype(float)
    pred_sum = cm.sum(axis=0).astype(float)
    true_sum = cm.sum(axis=1).astype(float)
    precision = np.divide(tp, pred_sum, out=np.zeros_like(tp), where=pred_sum > 0)
    recall = np.divide(tp, true_sum, out=np.zeros_like(tp), where=true_sum > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return pd.DataFrame(
        {"Speaker": labels, "Precision": precision, "Recall": recall,
         "F1-Score": f1, "Support": true_sum.astype(int)}
    )


cm = confusion(results, LABELS)
report = per_class_metrics(cm, LABELS)
accuracy = np.trace(cm) / cm.sum()
w = report["Support"] / report["Support"].sum()
summary_metrics = pd.DataFrame(
    {
        "Metrik": ["Accuracy", "Precision (Macro)", "Recall (Macro)", "F1-Score (Macro)",
                   "Precision (Weighted)", "Recall (Weighted)", "F1-Score (Weighted)"],
        "Nilai": [
            accuracy,
            report["Precision"].mean(), report["Recall"].mean(), report["F1-Score"].mean(),
            (report["Precision"] * w).sum(), (report["Recall"] * w).sum(), (report["F1-Score"] * w).sum(),
        ],
    }
)
M = dict(zip(summary_metrics["Metrik"], summary_metrics["Nilai"]))

# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎙️ Speaker Recognition")
    st.caption("MFCC + Dynamic Time Warping • Tugas ADS Week 13")
    st.markdown("---")
    st.markdown("**Pertanyaan analisis**")
    st.info("Seberapa baik MFCC + DTW dapat mengidentifikasi speaker dari beberapa rekaman suara?")
    st.markdown("**Alur analisis**")
    st.markdown(
        "1. Baca 4 speaker & file WAV\n"
        "2. EDA\n"
        "3. Ekstraksi MFCC\n"
        "4. Split train/test\n"
        "5. Klasifikasi DTW\n"
        "6. Evaluasi"
    )
    st.markdown("---")
    st.caption(
        "Dataset: [Kaggle - Speaker Recognition Audio Dataset]"
        "(https://www.kaggle.com/datasets/vjcalling/speaker-recognition-audio-dataset)"
    )

# ---------------------------------------------------------------------------
# HEADER
# ---------------------------------------------------------------------------
st.title("🎙️ Speaker Recognition dengan MFCC + DTW")
st.caption("Dashboard hasil analisis dari notebook — data sudah tertanam, tidak perlu upload file.")

tabs = st.tabs(
    [
        "📌 Ringkasan",
        "📂 Data & EDA",
        "⚙️ Metode",
        "🎯 Hasil Prediksi",
        "📊 Evaluasi",
        "🔍 Analisis Kesalahan",
        "🧪 Simulasi DTW",
        "🧭 Kesimpulan & Saran",
    ]
)

# ===========================================================================
# TAB 1 - RINGKASAN
# ===========================================================================
with tabs[0]:
    st.subheader("Executive Summary")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Speaker", "4")
    c2.metric("File Audio", f"{speaker_df['Jumlah File'].sum()}")
    c3.metric("Train / Test", f"{speaker_df['Train'].sum()} / {speaker_df['Test'].sum()}")
    c4.metric("Accuracy", f"{M['Accuracy']*100:.2f}%")
    c5.metric("Macro F1", f"{M['F1-Score (Macro)']*100:.2f}%")

    left, right = st.columns(2)
    with left:
        card(
            "<b>🎯 Tujuan Analisis</b><br>Mengukur seberapa baik <b>MFCC</b> yang dikombinasikan "
            "dengan <b>DTW</b> mengidentifikasi identitas speaker dari karakteristik suaranya. "
            "MFCC mengekstraksi fitur akustik, DTW mengukur kemiripan pola fitur antar rekaman.",
            PASTEL["blue"],
        )
        card(
            f"<b>🗂️ Data</b><br>4 speaker (Speaker0027, 0041, 0044, 0049), "
            f"{speaker_df['Jumlah File'].sum()} file WAV dengan total sekitar "
            f"{speaker_df['Ukuran (MiB)'].sum():.2f} MiB. Setiap rekaman hanya memakai "
            f"8 detik pertama.",
            PASTEL["mint"],
        )
    with right:
        card(
            "<b>✅ Temuan Utama</b><br>"
            f"Model benar pada <b>{int(np.trace(cm))} dari {int(cm.sum())}</b> file uji "
            f"(accuracy {M['Accuracy']*100:.2f}%). Speaker0041 dan Speaker0049 dikenali sempurna. "
            "Kedua file Speaker0027 salah diprediksi sebagai Speaker0044.",
            PASTEL["yellow"],
        )
        card(
            "<b>⚠️ Catatan</b><br>Hanya 7 file uji, sehingga setiap kesalahan sangat "
            "memengaruhi metrik. Hasil ini sebaiknya dibaca sebagai indikasi awal, bukan "
            "kesimpulan final.",
            PASTEL["pink"],
        )

    st.markdown("#### Ringkasan Metrik")
    fig = px.bar(
        summary_metrics, x="Metrik", y="Nilai", text=summary_metrics["Nilai"].map("{:.1%}".format),
        color="Metrik",
        color_discrete_sequence=[PASTEL[k] for k in ("pink", "blue", "mint", "yellow", "lavender", "peach")] + [PASTEL["blue"]],
    )
    fig.update_traces(textposition="outside", marker_line_color="#FFFFFF", marker_line_width=2)
    fig.update_layout(showlegend=False, yaxis=dict(range=[0, 1.1], tickformat=".0%"))
    st.plotly_chart(style_fig(fig, 380), width="stretch")

# ===========================================================================
# TAB 2 - DATA & EDA
# ===========================================================================
with tabs[1]:
    st.subheader("Data & Exploratory Data Analysis")
    st.dataframe(
        speaker_df.style.format({"Ukuran (MiB)": "{:.2f}", "Rata-rata Durasi (detik)": "{:.2f}"})
        .background_gradient(cmap="PuBu", subset=["Jumlah File", "Ukuran (MiB)"]),
        width="stretch",
        hide_index=True,
    )

    a, b, c = st.columns(3)
    with a:
        fig = px.bar(speaker_df, x="Speaker", y="Jumlah File", color="Speaker",
                     color_discrete_map=SPEAKER_COLORS, text="Jumlah File",
                     title="Jumlah Rekaman per Speaker")
        fig.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig, 340), width="stretch")
    with b:
        fig = px.bar(speaker_df, x="Speaker", y="Ukuran (MiB)", color="Speaker",
                     color_discrete_map=SPEAKER_COLORS, text=speaker_df["Ukuran (MiB)"].round(2),
                     title="Total Ukuran Audio (MiB)")
        fig.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig, 340), width="stretch")
    with c:
        fig = px.bar(speaker_df, x="Speaker", y="Rata-rata Durasi (detik)", color="Speaker",
                     color_discrete_map=SPEAKER_COLORS, text=speaker_df["Rata-rata Durasi (detik)"].round(1),
                     title="Rata-rata Durasi Rekaman (detik)")
        fig.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig, 340), width="stretch")

    card(
        "💡 <b>Insight:</b> Speaker0044 hanya punya 3 file dengan ukuran total ±1 MiB (rata-rata durasi "
        "±46 detik), jauh lebih sedikit dari speaker lain. Data yang tidak seimbang ini dapat memengaruhi "
        "hasil klasifikasi. Semua speaker memiliki satu nilai sample rate unik (konsisten).",
        PASTEL["peach"],
    )

    st.markdown("#### Visualisasi dari Notebook")
    v1, v2 = st.columns(2)
    with v1:
        if (ASSETS / "waveform_mel.png").exists():
            st.image(str(ASSETS / "waveform_mel.png"), caption="Waveform dan Mel Spectrogram (8 detik pertama)")
    with v2:
        if (ASSETS / "mfcc.png").exists():
            st.image(str(ASSETS / "mfcc.png"), caption="Matriks MFCC (13 koefisien x 251 frame)")
    if (ASSETS / "durasi.png").exists():
        st.image(str(ASSETS / "durasi.png"), caption="Distribusi durasi rekaman", width=520)

# ===========================================================================
# TAB 3 - METODE
# ===========================================================================
with tabs[2]:
    st.subheader("Metode & Parameter")
    p1, p2 = st.columns([1, 1])
    with p1:
        st.markdown("##### Parameter Analisis")
        st.dataframe(
            pd.DataFrame({"Parameter": list(PARAMS.keys()), "Nilai": [str(v) for v in PARAMS.values()]}),
            width="stretch", hide_index=True,
        )
    with p2:
        st.markdown("##### Alur Klasifikasi DTW")
        card("<b>1️⃣ Preprocessing</b><br>Audio diubah ke mono, 16.000 Hz, dipotong 8 detik pertama.", PASTEL["blue"])
        card("<b>2️⃣ Ekstraksi MFCC</b><br>13 koefisien MFCC dari setiap rekaman (matriks 13 x 251).", PASTEL["mint"])
        card("<b>3️⃣ Hitung jarak DTW</b><br>Setiap file uji dibandingkan dengan semua file train. "
             "Jarak dibagi panjang alignment path agar mudah dibandingkan.", PASTEL["yellow"])
        card("<b>4️⃣ Prediksi</b><br>Ambil jarak terkecil per speaker; speaker dengan jarak "
             "terkecil menjadi hasil prediksi (1-nearest neighbor).", PASTEL["pink"])

    st.markdown("##### Pembagian Data Train / Test")
    split_long = speaker_df.melt(id_vars="Speaker", value_vars=["Train", "Test"],
                                 var_name="Set", value_name="Jumlah")
    fig = px.bar(split_long, x="Speaker", y="Jumlah", color="Set", barmode="group", text="Jumlah",
                 color_discrete_map={"Train": PASTEL["blue"], "Test": PASTEL["pink"]})
    st.plotly_chart(style_fig(fig, 340), width="stretch")

# ===========================================================================
# TAB 4 - HASIL PREDIKSI
# ===========================================================================
with tabs[3]:
    st.subheader("Hasil Prediksi pada Data Uji")
    show = results[["Data Uji", "Aktual", "Prediksi", "Jarak DTW Terbaik", "Status"]]

    def _row_color(row):
        color = "#E3F8EC" if row["Status"].startswith("✅") else "#FFE3E1"
        return [f"background-color: {color}"] * len(row)

    st.dataframe(
        show.style.apply(_row_color, axis=1).format({"Jarak DTW Terbaik": "{:.3f}"}),
        width="stretch", hide_index=True,
    )

    fig = px.bar(
        results, x="Data Uji", y="Jarak DTW Terbaik", color="Status",
        color_discrete_map={"✅ Benar": OK_COLOR, "❌ Salah": ERR_COLOR},
        hover_data=["Aktual", "Prediksi"], text=results["Jarak DTW Terbaik"].round(1),
        title="Jarak DTW Terbaik per Data Uji",
    )
    st.plotly_chart(style_fig(fig, 380), width="stretch")
    card(
        "💡 <b>Insight:</b> Dua prediksi dengan jarak terbesar (±126-127) adalah kesalahan Speaker0027. "
        "Jarak yang besar menandakan model kurang yakin, sehingga jarak DTW dapat dipakai sebagai "
        "indikator kepercayaan prediksi.",
        PASTEL["lavender"],
    )

# ===========================================================================
# TAB 5 - EVALUASI
# ===========================================================================
with tabs[4]:
    st.subheader("Evaluasi Model")
    e1, e2 = st.columns([1, 1])
    with e1:
        st.markdown("##### Ringkasan Metrik")
        st.dataframe(
            summary_metrics.style.format({"Nilai": "{:.4f}"}).background_gradient(cmap="PuBu", subset=["Nilai"]),
            width="stretch", hide_index=True,
        )
        st.markdown("##### Classification Report per Speaker")
        st.dataframe(
            report.style.format({"Precision": "{:.4f}", "Recall": "{:.4f}", "F1-Score": "{:.4f}"})
            .background_gradient(cmap="PuBu", subset=["Precision", "Recall", "F1-Score"]),
            width="stretch", hide_index=True,
        )
    with e2:
        st.markdown("##### Confusion Matrix")
        fig = go.Figure(
            go.Heatmap(
                z=cm, x=LABELS, y=LABELS, text=cm, texttemplate="%{text}",
                colorscale=[[0, "#FFFFFF"], [0.5, "#D6E9FF"], [1, "#A9CCF5"]],
                showscale=False, xgap=3, ygap=3, textfont=dict(size=20),
            )
        )
        fig.update_layout(xaxis_title="Prediksi", yaxis_title="Aktual", yaxis_autorange="reversed")
        st.plotly_chart(style_fig(fig, 420), width="stretch")

    st.markdown("##### Precision, Recall, dan F1 per Speaker")
    long = report.melt(id_vars="Speaker", value_vars=["Precision", "Recall", "F1-Score"],
                       var_name="Metrik", value_name="Nilai")
    fig = px.bar(long, x="Speaker", y="Nilai", color="Metrik", barmode="group",
                 color_discrete_map={"Precision": PASTEL["pink"], "Recall": PASTEL["blue"], "F1-Score": PASTEL["mint"]})
    fig.update_layout(yaxis=dict(range=[0, 1.05], tickformat=".0%"))
    st.plotly_chart(style_fig(fig, 380), width="stretch")

# ===========================================================================
# TAB 6 - ANALISIS KESALAHAN
# ===========================================================================
with tabs[5]:
    st.subheader("Analisis Kesalahan")
    wrong = results[~results["Benar?"]]
    st.metric("Salah prediksi", f"{len(wrong)} dari {len(results)} file uji")

    conf = (wrong.groupby(["Aktual", "Prediksi"]).size().reset_index(name="Jumlah")
            .sort_values("Jumlah", ascending=False))
    st.markdown("##### Pasangan speaker yang tertukar")
    st.dataframe(conf, width="stretch", hide_index=True)

    card(
        "<b>🔎 Speaker0027 → Speaker0044 (2 kasus)</b><br>"
        "Kedua file uji Speaker0027 diprediksi sebagai Speaker0044, sehingga recall Speaker0027 = 0% "
        "dan precision Speaker0044 turun menjadi 33,33%. Pola fitur MFCC kedua speaker pada subset ini "
        "tampak mirip sehingga DTW memilih Speaker0044 sebagai jarak terkecil.",
        PASTEL["pink"],
    )
    card(
        "<b>🧩 Kemungkinan penyebab</b><br>"
        "• Data sangat sedikit (4-5 file per speaker, hanya 2 file train untuk Speaker0044).<br>"
        "• Hanya 8 detik pertama yang dipakai, sehingga variasi suara belum terwakili.<br>"
        "• Fitur MFCC statis tanpa normalisasi (mis. CMVN) atau delta/delta-delta.<br>"
        "• Bila file berasal dari sumber rekaman yang sama, kondisi rekaman yang mirip dapat memengaruhi skor.",
        PASTEL["yellow"],
    )

# ===========================================================================
# TAB 7 - SIMULASI DTW
# ===========================================================================
with tabs[6]:
    st.subheader("Simulasi DTW (Ilustrasi)")
    st.caption(
        "Demo edukatif dengan sinyal sintetis — bukan data audio asli. "
        "Memperlihatkan bagaimana DTW menyelaraskan dua pola yang berbeda kecepatan."
    )

    s1, s2, s3 = st.columns(3)
    stretch = s1.slider("Peregangan waktu sinyal B", 0.6, 1.6, 1.25, 0.05)
    shift = s2.slider("Pergeseran fase sinyal B", 0.0, 1.5, 0.4, 0.05)
    noise = s3.slider("Noise sinyal B", 0.0, 0.5, 0.05, 0.01)

    rng = np.random.default_rng(42)
    t_a = np.linspace(0, 4 * np.pi, 80)
    t_b = np.linspace(0, 4 * np.pi * stretch, int(80 * stretch))
    sig_a = np.sin(t_a) + 0.5 * np.sin(2.3 * t_a)
    sig_b = np.sin(t_b + shift) + 0.5 * np.sin(2.3 * (t_b + shift)) + rng.normal(0, noise, len(t_b))

    def dtw(x: np.ndarray, y: np.ndarray):
        n, m = len(x), len(y)
        cost = np.abs(x[:, None] - y[None, :])
        acc = np.full((n + 1, m + 1), np.inf)
        acc[0, 0] = 0
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                acc[i, j] = cost[i - 1, j - 1] + min(acc[i - 1, j], acc[i, j - 1], acc[i - 1, j - 1])
        i, j, path = n, m, []
        while i > 0 and j > 0:
            path.append((i - 1, j - 1))
            step = np.argmin([acc[i - 1, j - 1], acc[i - 1, j], acc[i, j - 1]])
            if step == 0:
                i, j = i - 1, j - 1
            elif step == 1:
                i -= 1
            else:
                j -= 1
        return acc[n, m], path[::-1]

    total_cost, path = dtw(sig_a, sig_b)
    norm_cost = total_cost / len(path)
    euclid = float(np.mean(np.abs(sig_a[: min(len(sig_a), len(sig_b))] - sig_b[: min(len(sig_a), len(sig_b))])))

    m1, m2 = st.columns(2)
    m1.metric("Jarak DTW (dinormalisasi path)", f"{norm_cost:.3f}")
    m2.metric("Jarak langsung tanpa alignment", f"{euclid:.3f}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(y=sig_a + 3, mode="lines", name="Sinyal A", line=dict(color="#F7A1C4", width=3)))
    fig.add_trace(go.Scatter(y=sig_b, mode="lines", name="Sinyal B", line=dict(color="#8EC5FC", width=3)))
    for i, j in path[::4]:
        fig.add_trace(go.Scatter(x=[i, j], y=[sig_a[i] + 3, sig_b[j]],
                                 mode="lines", line=dict(color="#D8C9F5", width=1),
                                 showlegend=False, hoverinfo="skip"))
    fig.update_layout(title="Dua sinyal dan garis penyelarasan DTW")
    st.plotly_chart(style_fig(fig, 400), width="stretch")
    card(
        "💡 DTW mengizinkan satu titik pada sinyal A dipasangkan dengan beberapa titik pada sinyal B, "
        "sehingga pola yang sama tetapi berbeda kecepatan tetap dianggap mirip. Pada notebook, hal yang "
        "sama dilakukan terhadap matriks MFCC (13 x 251) dengan jarak Euclidean.",
        PASTEL["mint"],
    )

# ===========================================================================
# TAB 8 - KESIMPULAN & SARAN
# ===========================================================================
with tabs[7]:
    st.subheader("Kesimpulan")
    card(
        f"MFCC + DTW dapat dipakai untuk identifikasi speaker. Model memperoleh accuracy "
        f"<b>{M['Accuracy']*100:.2f}%</b>, macro recall <b>{M['Recall (Macro)']*100:.2f}%</b>, dan macro F1 "
        f"<b>{M['F1-Score (Macro)']*100:.2f}%</b>. Speaker0041 dan Speaker0049 dikenali sempurna, tetapi "
        f"Speaker0027 sulit dibedakan dari Speaker0044. Performa belum konsisten untuk semua speaker.",
        PASTEL["blue"],
    )

    st.subheader("Keterbatasan")
    card(
        "• Hanya 18 rekaman dari 4 speaker, dan 7 file uji.<br>"
        "• Hanya 8 detik pertama tiap rekaman yang dianalisis.<br>"
        "• Pembagian data per file; bila beberapa file berasal dari sumber rekaman yang sama, "
        "evaluasi bisa terlalu optimistis.",
        PASTEL["peach"],
    )

    st.subheader("Rencana Pengembangan (dari notebook)")
    card(
        "• Menambah jumlah rekaman per speaker.<br>"
        "• Membandingkan durasi audio berbeda (5, 8, 10 detik).<br>"
        "• Membagi data berdasarkan sumber rekaman bila informasinya tersedia.<br>"
        "• Mencoba ekstraksi fitur atau algoritma klasifikasi lain sebagai pembanding.",
        PASTEL["mint"],
    )

    st.subheader("💡 Rekomendasi Tab Tambahan untuk Analisis")
    rec = pd.DataFrame(
        {
            "Tab yang disarankan": [
                "Sensitivitas Parameter",
                "Cross-Validation",
                "Uji Audio Baru",
                "Perbandingan Metode",
                "Matriks Jarak DTW",
                "Normalisasi Fitur",
            ],
            "Isi": [
                "Bandingkan accuracy untuk durasi 5/8/10 detik dan n_mfcc 13/20/40.",
                "Leave-one-out atau k-fold agar hasil tidak bergantung pada satu split acak.",
                "Upload WAV, ekstraksi MFCC, lalu prediksi speaker beserta jarak DTW.",
                "Bandingkan DTW dengan GMM, SVM, atau k-NN pada rata-rata MFCC.",
                "Heatmap jarak semua pasangan file (test x train) untuk melihat speaker yang mirip.",
                "Uji CMVN, delta/delta-delta MFCC, atau pemotongan jeda (silence trimming).",
            ],
            "Alasan": [
                "Memastikan konfigurasi 8 detik / 13 MFCC memang yang terbaik.",
                "Dengan 7 file uji, satu kesalahan mengubah accuracy ±14%.",
                "Membuat dashboard interaktif, bukan hanya laporan statis.",
                "Menjawab apakah masalah ada pada fitur, metrik, atau klasifier.",
                "Menjelaskan mengapa Speaker0027 tertukar dengan Speaker0044.",
                "Berpotensi memperbaiki kemiripan Speaker0027 dan Speaker0044.",
            ],
        }
    )
    st.dataframe(rec, width="stretch", hide_index=True)
    st.caption(
        "Tab-tab di atas memerlukan file audio atau komputasi ulang di notebook, "
        "sehingga belum disertakan pada dashboard ini."
    )
