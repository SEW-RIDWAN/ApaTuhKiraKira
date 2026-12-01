import io
import json
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import sbox_ca_core as ca

st.set_page_config(
    page_title="S-Box CA & Enkripsi Gambar",
    page_icon="🔐",
    layout="wide"
)

st.title("🔐 S-Box Cellular Automata, Evaluasi Kriptografi & Enkripsi Gambar")
st.markdown(
    "Aplikasi menampilkan **Tabel S-Box (16×16)** dan **Inverse S-Box ($S^{-1}$)** dari konstruksi "
    "**Cellular Automata (tanpa polinomial)** maupun **S-Box yang sudah Anda buat**, dilengkapi "
    "**7 Metrik Validitas Kriptografi** serta **Enkripsi & Dekripsi Gambar + Visualisasi Histogram**."
)

# ==============================================================================
# SIDEBAR: PILIH SUMBER S-BOX
# ==============================================================================
st.sidebar.header("⚙️ Sumber & Konfigurasi S-Box")
sbox_source = st.sidebar.radio(
    "Pilih Sumber S-Box:",
    [
        "Bangkitkan Otomatis (Cellular Automata)",
        "Gunakan S-Box yang Sudah Saya Buat (Upload / Input)"
    ]
)

has_affine = False
res = None

if sbox_source.startswith("Bangkitkan"):
    rule_1 = st.sidebar.selectbox("Wolfram Rule CA 1 (Generasi Genap)", [30, 86, 135, 149, 45, 75, 89, 101], index=0)
    rule_2 = st.sidebar.selectbox("Wolfram Rule CA 2 (Generasi Ganjil)", [86, 30, 135, 149, 45, 75, 89, 101], index=0)
    generations = st.sidebar.slider("Jumlah Generasi Evolusi CA", 12, 32, 16, 2)
    seed = st.sidebar.number_input("Seed State Kontrol CA", 1, 99999, 42, 1)
    use_affine = st.sidebar.checkbox("Terapkan Matriks Afin CA (8×8)", value=True)
    optimize_nl = st.sidebar.checkbox("Aktifkan Optimasi Nonlinearity CA", value=True)
    opt_steps = st.sidebar.slider("Iterasi Optimasi Seluler", 1500, 4000, 2000, 250, disabled=not optimize_nl)

    @st.cache_data
    def run_ca_pipeline(r1: int, r2: int, gen: int, sd: int, opt: bool, steps: int, aff: bool):
        r = ca.generate_ca_sbox_with_affine(
            rule_1=r1, rule_2=r2, generations=gen, seed=sd,
            optimize_nl=opt, opt_steps=steps, use_affine=aff
        )
        return r

    res = run_ca_pipeline(rule_1, rule_2, generations, seed, optimize_nl, opt_steps, use_affine)
    sbox = res["sbox"]
    inv_sbox = res["inv_sbox"]
    has_affine = True
else:
    st.sidebar.info("Unggah file CSV/JSON S-Box atau tempel 256 nilai S-Box Anda di bawah ini.")
    custom_fmt = st.sidebar.radio("Format Angka Input:", ["Hexadecimal (00–FF)", "Desimal (0–255)"], horizontal=True)
    uploaded_sbox_file = st.sidebar.file_uploader("Unggah File S-Box (.csv / .json / .txt)", type=["csv", "json", "txt"])
    pasted_sbox_text = st.sidebar.text_area(
        "Atau tempel 256 nilai S-Box di sini:",
        height=120,
        placeholder="Contoh: 63 7C 77 7B F2 6B 6F C5 ..."
    )

    try:
        if uploaded_sbox_file is not None:
            raw_content = uploaded_sbox_file.getvalue().decode("utf-8", errors="ignore")
            sbox = ca.parse_custom_sbox(raw_content, is_hex=custom_fmt.startswith("Hex"))
        elif pasted_sbox_text.strip():
            sbox = ca.parse_custom_sbox(pasted_sbox_text, is_hex=custom_fmt.startswith("Hex"))
        else:
            # Fallback sementara ke default CA sampai pengguna mengisi S-Box kustom
            res = ca.generate_ca_sbox_with_affine()
            sbox = res["sbox"]
            has_affine = True
            st.sidebar.warning("Menampilkan S-Box default sementara menunggu file/teks S-Box Anda.")
        inv_sbox = ca.compute_inverse_sbox(sbox)
    except Exception as err:
        st.sidebar.error(f"Format S-Box tidak valid: {err}")
        st.stop()

metrics = ca.evaluate_sbox(sbox)

# ==============================================================================
# RINGKASAN 7 METRIK KRIPTOGRAFI
# ==============================================================================
if metrics["is_bijective"]:
    info_extra = (
        f" | Konstanta Afin `c` = `0x{res['affine_const_byte']:02X}` | Fixed Points = `{res['fixed_points']}`"
        if has_affine and res is not None else ""
    )
    st.success(f"✅ **S-Box Aktif Valid (Bijektif {metrics['unique_count']}/256)**{info_extra}")

st.subheader("📊 Ringkasan 7 Metrik Evaluasi Kriptografi")
c1, c2, c3, c4, c5, c6, c7 = st.columns(7)
c1.metric("NL (Avg)", f"{metrics['NL_avg']:.2f}", f"Min: {int(metrics['NL_min'])}")
c2.metric("BIC-NL (Avg)", f"{metrics['BIC_NL_avg']:.2f}", f"Min: {int(metrics['BIC_NL_min'])}")
c3.metric("SAC", f"{metrics['SAC']:.4f}", f"Δ: {metrics['SAC_offset']:.4f}")
c4.metric("BIC-SAC", f"{metrics['BIC_SAC']:.4f}", f"Δ: {abs(metrics['BIC_SAC'] - 0.5):.4f}")
c5.metric("LAP", f"{metrics['LAP']:.5f}", "Ideal: 0.0625")
c6.metric("DAP", f"{metrics['DAP']:.5f}", f"DU: {metrics['Diff_Uniformity']}")
c7.metric("S-VALUE", f"{metrics['S_VALUE']:.4f}", f"Skor: {metrics['S_SCORE']:.1f}%")

# ==============================================================================
# TABS UTAMA
# ==============================================================================
tab_img, tab_sbox, tab_inv, tab_aff, tab_nl, tab_sac, tab_ddt = st.tabs([
    "🖼️ Enkripsi & Dekripsi Gambar + Histogram",
    "🟦 Tabel S-Box (16×16)",
    "🔁 Tabel Inverse S-Box (16×16)",
    "🔢 Matriks Afin (8×8)",
    "📈 NL & BIC-NL",
    "🌡️ SAC & BIC-SAC",
    "📉 LAP, DAP & Radar"
])

# ------------------------------------------------------------------------------
# TAB 1: ENKRIPSI & DEKRIPSI GAMBAR + VISUALISASI HISTOGRAM
# ------------------------------------------------------------------------------
with tab_img:
    st.subheader("🖼️ Enkripsi & Dekripsi Gambar Pribadi Menggunakan S-Box")
    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([1.4, 1.2, 1])

    with col_ctrl1:
        uploaded_img = st.file_uploader(
            "Unggah File Gambar Pribadi Anda (PNG, JPG, JPEG, BMP):",
            type=["png", "jpg", "jpeg", "bmp"]
        )
    with col_ctrl2:
        cipher_mode = st.selectbox(
            "Mode Enkripsi S-Box:",
            [
                "S-Box + Difusi CA (2D-CBC)",
                "Substitusi S-Box Murni (ECB)"
            ],
            help="Mode 2D-CBC menggabungkan substitusi S-Box dan difusi berantai CA agar histogram terenkripsi datar/merata."
        )
    with col_ctrl3:
        img_key_seed = st.number_input(
            "Kunci Rahasia Gambar (Key Seed):",
            min_value=1, max_value=999999, value=12345, step=1
        )

    if uploaded_img is not None:
        pil_img = Image.open(uploaded_img)
        if pil_img.mode != "L":
            pil_img = pil_img.convert("RGB")
        orig_img = np.array(pil_img, dtype=np.uint8)
        img_label = f"File pengguna: `{uploaded_img.name}` ({orig_img.shape[1]}×{orig_img.shape[0]} piksel)"
    else:
        orig_img = ca.create_sample_image(256, 256)
        img_label = "Menggunakan gambar contoh bawaan (256×256). Unggah file di atas untuk memakai gambar pribadi Anda."

    st.caption(img_label)

    # Proses Enkripsi & Dekripsi
    enc_img = ca.encrypt_image_sbox(orig_img, sbox=sbox, key_seed=int(img_key_seed), mode=cipher_mode)
    dec_img = ca.decrypt_image_sbox(enc_img, sbox=sbox, key_seed=int(img_key_seed), mode=cipher_mode)

    is_exact_match = np.array_equal(orig_img, dec_img)
    ent_orig = ca.compute_shannon_entropy(orig_img)
    ent_enc = ca.compute_shannon_entropy(enc_img)
    ent_dec = ca.compute_shannon_entropy(dec_img)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Entropi Gambar Asli", f"{ent_orig:.4f}")
    m2.metric("Entropi Terenkripsi", f"{ent_enc:.4f}", f"{ent_enc - ent_orig:+.4f} (Ideal: 8.00)")
    m3.metric("Entropi Hasil Dekripsi", f"{ent_dec:.4f}")
    m4.metric("Validasi Dekripsi (S⁻¹)", "100% IDENTIK" if is_exact_match else "BERBEDA")

    # Visualisasi Gambar & Histogram
    fig_img_hist = ca.plot_image_encryption_and_histograms(orig_img, enc_img, dec_img)
    st.pyplot(fig_img_hist)
    plt.close(fig_img_hist)

    # Tombol Unduh Gambar Terenkripsi & Terdekripsi (PNG Lossless)
    buf_enc = io.BytesIO()
    Image.fromarray(enc_img).save(buf_enc, format="PNG")
    buf_dec = io.BytesIO()
    Image.fromarray(dec_img).save(buf_dec, format="PNG")

    dl_c1, dl_c2 = st.columns(2)
    dl_c1.download_button(
        "⬇️ Unduh Gambar Terenkripsi (.PNG)",
        data=buf_enc.getvalue(),
        file_name="encrypted_sbox_image.png",
        mime="image/png"
    )
    dl_c2.download_button(
        "⬇️ Unduh Gambar Hasil Dekripsi (.PNG)",
        data=buf_dec.getvalue(),
        file_name="decrypted_sbox_image.png",
        mime="image/png"
    )

    # Fitur Dekripsi File Terenkripsi Terpisah
    with st.expander("🔓 Punya File Gambar Terenkripsi (.PNG) yang Ingin Didekripsi Langsung?"):
        enc_upload = st.file_uploader(
            "Unggah File Gambar Terenkripsi (.PNG) untuk didekripsi dengan S-Box & Kunci di atas:",
            type=["png"],
            key="decrypt_uploader"
        )
        if enc_upload is not None:
            enc_pil = Image.open(enc_upload)
            if enc_pil.mode != "L":
                enc_pil = enc_pil.convert("RGB")
            enc_uploaded_arr = np.array(enc_pil, dtype=np.uint8)
            recovered_arr = ca.decrypt_image_sbox(enc_uploaded_arr, sbox=sbox, key_seed=int(img_key_seed), mode=cipher_mode)

            col_u1, col_u2 = st.columns(2)
            col_u1.image(enc_uploaded_arr, caption="Gambar Terenkripsi yang Diunggah", use_container_width=True)
            col_u2.image(recovered_arr, caption="Hasil Dekripsi Menggunakan Inverse S-Box (S⁻¹)", use_container_width=True)

            buf_rec = io.BytesIO()
            Image.fromarray(recovered_arr).save(buf_rec, format="PNG")
            st.download_button(
                "⬇️ Unduh Hasil Dekripsi (.PNG)",
                data=buf_rec.getvalue(),
                file_name="hasil_dekripsi.png",
                mime="image/png",
                key="dl_rec_btn"
            )

# ------------------------------------------------------------------------------
# TAB 2: TABEL S-BOX (16x16)
# ------------------------------------------------------------------------------
with tab_sbox:
    col_t1, col_h1 = st.columns([1, 1.15])
    with col_t1:
        fmt_s = st.radio("Format Tabel S-Box:", ["Hexadecimal (00–FF)", "Desimal (0–255)"], horizontal=True, key="fmt_s")
        df_sbox = ca.sbox_to_dataframe(sbox, hex_format=fmt_s.startswith("Hex"))
        st.dataframe(df_sbox, use_container_width=True, height=560)
        st.download_button("⬇️ Unduh Tabel S-Box (CSV)", data=df_sbox.to_csv().encode("utf-8"), file_name="sbox_16x16.csv", mime="text/csv")
    with col_h1:
        fig_s = ca.plot_sbox_heatmap(sbox, title="Heatmap Matriks S-Box 16×16 (Hex)", cmap="YlGnBu")
        st.pyplot(fig_s)
        plt.close(fig_s)

    st.markdown("#### Tabel Ringkasan 7 Metrik Evaluasi Kriptografi")
    st.dataframe(ca.get_summary_table(metrics), use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# TAB 3: TABEL INVERSE S-BOX (16x16)
# ------------------------------------------------------------------------------
with tab_inv:
    col_t2, col_h2 = st.columns([1, 1.15])
    with col_t2:
        fmt_inv = st.radio("Format Tabel Inverse S-Box:", ["Hexadecimal (00–FF)", "Desimal (0–255)"], horizontal=True, key="fmt_inv")
        df_inv = ca.sbox_to_dataframe(inv_sbox, hex_format=fmt_inv.startswith("Hex"))
        st.dataframe(df_inv, use_container_width=True, height=560)
        st.download_button("⬇️ Unduh Tabel Inverse S-Box (CSV)", data=df_inv.to_csv().encode("utf-8"), file_name="inverse_sbox_16x16.csv", mime="text/csv")
    with col_h2:
        fig_inv = ca.plot_sbox_heatmap(inv_sbox, title="Heatmap Matriks Inverse S-Box S⁻¹ 16×16 (Hex)", cmap="PuBuGn")
        st.pyplot(fig_inv)
        plt.close(fig_inv)

# ------------------------------------------------------------------------------
# TAB 4: MATRIKS AFIN (8x8)
# ------------------------------------------------------------------------------
with tab_aff:
    if has_affine and res is not None:
        A = res["affine_matrix"]
        A_inv = res["inv_affine_matrix"]
        c_vec = res["affine_const_vec"]
        col_a1, col_a2 = st.columns([1, 1.35])
        with col_a1:
            st.markdown("#### Matriks Afin $\mathbf{A}$ (8×8) & Konstanta $\mathbf{c}$")
            st.dataframe(ca.affine_to_dataframe(A, c_vec), use_container_width=True)
            st.markdown("#### Invers Matriks Afin $\mathbf{A}^{-1}$ (8×8)")
            st.dataframe(ca.affine_to_dataframe(A_inv), use_container_width=True)
        with col_a2:
            fig_aff = ca.plot_affine_matrices(A, c_vec, A_inv)
            st.pyplot(fig_aff)
            plt.close(fig_aff)
    else:
        st.info("Matriks Afin 8×8 tersedia saat menggunakan mode pembangkitan Cellular Automata.")

# ------------------------------------------------------------------------------
# TAB 5, 6, 7: VISUALISASI KRIPTOGRAFI
# ------------------------------------------------------------------------------
with tab_nl:
    fig_nl = ca.plot_nl_and_bic_nl(metrics)
    st.pyplot(fig_nl)
    plt.close(fig_nl)

with tab_sac:
    fig_sac = ca.plot_sac_and_bic_sac(metrics)
    st.pyplot(fig_sac)
    plt.close(fig_sac)

with tab_ddt:
    col_d1, col_d2 = st.columns([1.3, 1])
    with col_d1:
        fig_ddt = ca.plot_ddt_and_lat(metrics)
        st.pyplot(fig_ddt)
        plt.close(fig_ddt)
    with col_d2:
        fig_rad = ca.plot_radar_comparison(metrics)
        st.pyplot(fig_rad)
        plt.close(fig_rad)
