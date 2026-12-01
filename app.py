import json
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import sbox_ca_core as ca

st.set_page_config(
    page_title="S-Box Cellular Automata Analyzer",
    page_icon="🔐",
    layout="wide"
)

st.title("🔐 S-Box Cellular Automata, Matriks Afin & Inverse S-Box")
st.markdown(
    "Konstruksi S-Box 8×8 bijektif menggunakan **Reversible Partitioned Elementary Cellular Automata (RP-ECA)** "
    "dan **Matriks Afin CA 8×8** tanpa polinomial, lengkap dengan **Tabel Inverse S-Box ($S^{-1}$)** dan **7 Metrik Evaluasi Kriptografi**."
)

# --- SIDEBAR ---
st.sidebar.header("⚙️ Parameter Cellular Automata")
rule_1 = st.sidebar.selectbox("Wolfram Rule CA 1 (Generasi Genap)", [30, 86, 135, 149, 45, 75, 89, 101], index=0)
rule_2 = st.sidebar.selectbox("Wolfram Rule CA 2 (Generasi Ganjil)", [86, 30, 135, 149, 45, 75, 89, 101], index=0)
generations = st.sidebar.slider("Jumlah Generasi Evolusi CA", 12, 32, 16, 2)
seed = st.sidebar.number_input("Seed State Kontrol CA", 1, 99999, 42, 1)
use_affine = st.sidebar.checkbox("Terapkan Matriks Afin CA (8×8)", value=True)
optimize_nl = st.sidebar.checkbox("Aktifkan Optimasi Nonlinearity CA", value=True)
opt_steps = st.sidebar.slider("Iterasi Optimasi Seluler", 1500, 4000, 2000, 250, disabled=not optimize_nl)


@st.cache_data
def run_pipeline(r1: int, r2: int, gen: int, sd: int, opt: bool, steps: int, aff: bool):
    res = ca.generate_ca_sbox_with_affine(
        rule_1=r1, rule_2=r2, generations=gen, seed=sd,
        optimize_nl=opt, opt_steps=steps, use_affine=aff
    )
    mt_sbox = ca.evaluate_sbox(res["sbox"])
    mt_inv = ca.evaluate_sbox(res["inv_sbox"])
    return res, mt_sbox, mt_inv


res, metrics, inv_metrics = run_pipeline(rule_1, rule_2, generations, seed, optimize_nl, opt_steps, use_affine)
sbox = res["sbox"]
inv_sbox = res["inv_sbox"]
A = res["affine_matrix"]
A_inv = res["inv_affine_matrix"]
c_vec = res["affine_const_vec"]

st.success(
    f"✅ **Validasi Berhasil:** Bijektif = {metrics['unique_count']}/256 | "
    f"Konstanta Afin `c` = `0x{res['affine_const_byte']:02X}` | "
    f"Fixed Points = `{res['fixed_points']}` | Opposite Fixed Points = `{res['opposite_fixed_points']}`"
)

# --- RINGKASAN 7 METRIK ---
st.subheader("📊 Ringkasan 7 Metrik Evaluasi Kriptografi")
c1, c2, c3, c4, c5, c6, c7 = st.columns(7)
c1.metric("NL (Avg)", f"{metrics['NL_avg']:.2f}", f"Min: {int(metrics['NL_min'])}")
c2.metric("BIC-NL (Avg)", f"{metrics['BIC_NL_avg']:.2f}", f"Min: {int(metrics['BIC_NL_min'])}")
c3.metric("SAC", f"{metrics['SAC']:.4f}", f"Δ: {metrics['SAC_offset']:.4f}")
c4.metric("BIC-SAC", f"{metrics['BIC_SAC']:.4f}", f"Δ: {abs(metrics['BIC_SAC'] - 0.5):.4f}")
c5.metric("LAP", f"{metrics['LAP']:.5f}", "Ideal: 0.0625")
c6.metric("DAP", f"{metrics['DAP']:.5f}", f"DU: {metrics['Diff_Uniformity']}")
c7.metric("S-VALUE", f"{metrics['S_VALUE']:.4f}", f"Skor: {metrics['S_SCORE']:.1f}%")

st.dataframe(ca.get_summary_table(metrics), use_container_width=True, hide_index=True)

# --- TABS ---
tab_aff, tab_sbox, tab_inv, tab_nl, tab_sac, tab_ddt, tab_sim = st.tabs([
    "🔢 Matriks Afin (8×8)",
    "🟦 Tabel S-Box (16×16)",
    "🔁 Tabel Inverse S-Box (16×16)",
    "📈 NL & BIC-NL",
    "🌡️ SAC & BIC-SAC",
    "📉 LAP & DAP",
    "🧭 Radar & Simulasi"
])

with tab_aff:
    col_a1, col_a2 = st.columns([1, 1.35])
    with col_a1:
        st.markdown("#### Matriks Afin $\mathbf{A}$ (8×8) & Konstanta $\mathbf{c}$")
        st.dataframe(ca.affine_to_dataframe(A, c_vec), use_container_width=True)

        st.markdown("#### Invers Matriks Afin $\mathbf{A}^{-1}$ (8×8)")
        st.dataframe(ca.affine_to_dataframe(A_inv), use_container_width=True)

        aff_json = json.dumps({
            "affine_matrix_A": A.tolist(),
            "affine_const_c": c_vec.tolist(),
            "affine_const_hex": f"0x{res['affine_const_byte']:02X}",
            "inverse_affine_matrix_A_inv": A_inv.tolist()
        }, indent=2).encode("utf-8")
        st.download_button("⬇️ Unduh Matriks Afin (JSON)", data=aff_json, file_name="affine_matrix_ca.json", mime="application/json")

    with col_a2:
        fig_aff = ca.plot_affine_matrices(A, c_vec, A_inv)
        st.pyplot(fig_aff)
        plt.close(fig_aff)

with tab_sbox:
    col_t1, col_h1 = st.columns([1, 1.15])
    with col_t1:
        fmt_s = st.radio("Format Tabel S-Box:", ["Hexadecimal (00–FF)", "Desimal (0–255)"], horizontal=True, key="fmt_s")
        df_sbox = ca.sbox_to_dataframe(sbox, hex_format=fmt_s.startswith("Hex"))
        st.dataframe(df_sbox, use_container_width=True, height=560)
        st.download_button("⬇️ Unduh S-Box (CSV)", data=df_sbox.to_csv().encode("utf-8"), file_name="sbox_ca.csv", mime="text/csv")
    with col_h1:
        fig_s = ca.plot_sbox_heatmap(sbox, title="Matriks S-Box 16×16 Cellular Automata (Hex)", cmap="YlGnBu")
        st.pyplot(fig_s)
        plt.close(fig_s)

with tab_inv:
    col_t2, col_h2 = st.columns([1, 1.15])
    with col_t2:
        fmt_inv = st.radio("Format Tabel Inverse S-Box:", ["Hexadecimal (00–FF)", "Desimal (0–255)"], horizontal=True, key="fmt_inv")
        df_inv = ca.sbox_to_dataframe(inv_sbox, hex_format=fmt_inv.startswith("Hex"))
        st.dataframe(df_inv, use_container_width=True, height=560)
        st.download_button("⬇️ Unduh Inverse S-Box (CSV)", data=df_inv.to_csv().encode("utf-8"), file_name="inverse_sbox_ca.csv", mime="text/csv")
    with col_h2:
        fig_inv = ca.plot_sbox_heatmap(inv_sbox, title="Matriks Inverse S-Box (S⁻¹) 16×16 (Hex)", cmap="PuBuGn")
        st.pyplot(fig_inv)
        plt.close(fig_inv)

    st.markdown("#### Validasi Kriptografi Inverse S-Box ($S^{-1}$)")
    st.dataframe(ca.get_summary_table(inv_metrics), use_container_width=True, hide_index=True)

with tab_nl:
    fig_nl = ca.plot_nl_and_bic_nl(metrics)
    st.pyplot(fig_nl)
    plt.close(fig_nl)

with tab_sac:
    fig_sac = ca.plot_sac_and_bic_sac(metrics)
    st.pyplot(fig_sac)
    plt.close(fig_sac)

with tab_ddt:
    fig_ddt = ca.plot_ddt_and_lat(metrics)
    st.pyplot(fig_ddt)
    plt.close(fig_ddt)

with tab_sim:
    col_rad, col_sim = st.columns([1.15, 1])
    with col_rad:
        fig_rad = ca.plot_radar_comparison(metrics)
        st.pyplot(fig_rad)
        plt.close(fig_rad)
    with col_sim:
        st.markdown("### 🔄 Uji Substitusi S-Box & Inverse S-Box")
        sample_text = st.text_input("Masukkan teks uji:", value="KRIPTOGRAFI CA")
        if sample_text:
            raw_bytes = [ord(ch) & 0xFF for ch in sample_text]
            sub_bytes = [int(sbox[b]) for b in raw_bytes]
            rec_bytes = [int(inv_sbox[b]) for b in sub_bytes]
            st.write("**Plaintext (Hex):**", " ".join(f"{b:02X}" for b in raw_bytes))
            st.write("**Hasil Substitusi S(x):**", " ".join(f"{b:02X}" for b in sub_bytes))
            st.write("**Hasil Dekripsi S⁻¹(S(x)):**", f"`{''.join(chr(b) for b in rec_bytes)}`")
