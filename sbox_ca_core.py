import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

VERSION = "3.0-CA-AFFINE-INVSBOX"


# ==============================================================================
# 1. KONSTRUKSI S-BOX & MATRIKS AFIN CELLULAR AUTOMATA (TANPA POLINOMIAL)
# ==============================================================================
def wolfram_rule_bit(rule_num: int, left: int, center: int, right: int) -> int:
    """Evaluasi transisi 1 sel Elementary Cellular Automata (ECA) berdasarkan nomor Rule (0-255)."""
    neighborhood = (left << 2) | (center << 1) | right
    return (rule_num >> neighborhood) & 1


def generate_ca_control_grid(generations: int, seed: int = 42, ctrl_rule: int = 150) -> np.ndarray:
    """Membangkitkan matriks konstanta putaran 8-sel menggunakan evolusi 1D ECA siklik."""
    state = [(seed >> i) & 1 for i in range(8)]
    if sum(state) == 0:
        state = [1, 0, 1, 1, 0, 0, 1, 0]

    grid = np.zeros((generations, 8), dtype=np.int32)
    for g in range(generations):
        next_state = [0] * 8
        for i in range(8):
            left = state[(i - 1) % 8]
            center = state[i]
            right = state[(i + 1) % 8]
            active_rule = ctrl_rule if (g % 2 == 0) else 30
            next_state[i] = wolfram_rule_bit(active_rule, left, center, right)
        state = next_state
        grid[g] = state
    return grid


def gf2_matrix_inverse(matrix: np.ndarray) -> np.ndarray:
    """Menghitung invers matriks biner NxN di atas GF(2) menggunakan eliminasi Gauss-Jordan."""
    n = matrix.shape[0]
    aug = np.hstack([matrix.astype(np.int32) & 1, np.eye(n, dtype=np.int32)])

    for col in range(n):
        pivot = None
        for r in range(col, n):
            if aug[r, col] == 1:
                pivot = r
                break
        if pivot is None:
            raise ValueError("Matriks tidak invertible di GF(2).")
        if pivot != col:
            aug[[col, pivot]] = aug[[pivot, col]]
        for r in range(n):
            if r != col and aug[r, col] == 1:
                aug[r] ^= aug[col]

    return aug[:, n:]


def generate_ca_affine_matrix(seed: int = 42, rule_a: int = 30, rule_b: int = 90) -> tuple:
    """
    Membangkitkan Matriks Afin 8x8 yang invertible di GF(2) beserta inversnya (A^-1)
    dan kandidat vektor konstanta c dari evolusi Cellular Automata (tanpa polinomial).
    """
    state = [((seed * 13 + 7) >> i) & 1 for i in range(8)]
    if sum(state) == 0:
        state = [1, 0, 1, 0, 1, 1, 0, 1]

    rows = []
    basis = {}  # pivot_col -> reduced_row

    for step in range(256):
        next_state = [0] * 8
        active_rule = rule_a if (step % 2 == 0) else rule_b
        for i in range(8):
            l = state[(i - 1) % 8]
            c = state[i]
            r = state[(i + 1) % 8]
            next_state[i] = wolfram_rule_bit(active_rule, l, c, r)
        state = next_state

        if len(rows) < 8:
            cand = np.array(state, dtype=np.int32)
            reduced = cand.copy()
            for col in sorted(basis.keys()):
                if reduced[col] == 1:
                    reduced ^= basis[col]
            ones = np.where(reduced == 1)[0]
            if len(ones) > 0:
                basis[int(ones[0])] = reduced
                rows.append(cand)

    # Fallback jika belum mencapai 8 baris bebas linear
    if len(rows) < 8:
        A = np.eye(8, dtype=np.int32)
        for i in range(8):
            A[i, (i + 1) % 8] = 1
            A[i, (i + 2) % 8] = 1
    else:
        A = np.array(rows, dtype=np.int32)

    A_inv = gf2_matrix_inverse(A)
    c_vec = np.array(state, dtype=np.int32)
    return A, A_inv, c_vec


def apply_affine_transform(sbox: np.ndarray, A: np.ndarray, c_vec: np.ndarray) -> np.ndarray:
    """Menerapkan transformasi afin y = (A * x + c) mod 2 pada seluruh elemen S-Box."""
    bits = np.array([(sbox >> b) & 1 for b in range(8)], dtype=np.int32)  # shape (8, 256)
    transformed_bits = ((A @ bits) % 2) ^ c_vec.reshape(8, 1)
    out = np.zeros(256, dtype=np.int32)
    for b in range(8):
        out |= (transformed_bits[b] & 1) << b
    return out


def compute_inverse_sbox(sbox: np.ndarray) -> np.ndarray:
    """Menghitung tabel Inverse S-Box (S^-1) sehingga S^-1[S[x]] = x."""
    sbox = np.asarray(sbox, dtype=np.int32)
    if len(np.unique(sbox)) != 256:
        raise ValueError("S-Box tidak bijektif sehingga tidak memiliki invers unik.")
    return np.argsort(sbox).astype(np.int32)


def ca_evolve_byte(x: int, rule_1: int, rule_2: int, generations: int, ctrl_grid: np.ndarray) -> int:
    """Reversible Partitioned Elementary Cellular Automata (RP-ECA) non-linear."""
    cells = [(x >> b) & 1 for b in range(8)]

    for g in range(generations):
        rule = rule_1 if (g % 2 == 0) else rule_2
        parity = g % 2
        for i in range(parity, 8, 2):
            b1 = cells[(i - 1) % 8]
            b2 = cells[(i + 1) % 8]
            b3 = cells[(i + 3) % 8]
            ctrl = int(ctrl_grid[g, i])
            cells[i] ^= wolfram_rule_bit(rule, b1, b2, b3) ^ ctrl

    out = 0
    for b in range(8):
        out |= (cells[b] & 1) << b
    return out


def fwht_batch(mat: np.ndarray) -> np.ndarray:
    """Fast Walsh-Hadamard Transform (FWHT) tervektorisasi."""
    res = mat.astype(np.int32).copy()
    h = 1
    while h < 256:
        res = res.reshape(-1, 256 // (2 * h), 2, h)
        x = res[:, :, 0, :].copy()
        y = res[:, :, 1, :].copy()
        res[:, :, 0, :] = x + y
        res[:, :, 1, :] = x - y
        res = res.reshape(-1, 256)
        h *= 2
    return res


def _ca_optimization_cost(sbox: np.ndarray) -> tuple:
    """Fungsi biaya spektral Walsh untuk memaksimalkan NL dan BIC-NL."""
    funcs = np.empty((36, 256), dtype=np.int32)
    for j in range(8):
        funcs[j] = 1 - 2 * ((sbox >> j) & 1)

    idx = 8
    for j in range(8):
        for k in range(j + 1, 8):
            funcs[idx] = funcs[j] * funcs[k]
            idx += 1

    walsh = np.abs(fwht_batch(funcs))
    w_max_nl = int(np.max(walsh[:8]))
    w_max_bic = int(np.max(walsh[8:]))
    spectral_penalty = int(np.sum((walsh // 4) ** 4))
    return (w_max_nl, w_max_bic, spectral_penalty)


def generate_ca_sbox_with_affine(
    rule_1: int = 30,
    rule_2: int = 86,
    generations: int = 16,
    seed: int = 42,
    optimize_nl: bool = True,
    opt_steps: int = 2000,
    use_affine: bool = True
) -> dict:
    """
    Membangkitkan S-Box 8x8 berbasis Cellular Automata, Matriks Afin 8x8,
    Invers Matriks Afin 8x8, serta Tabel Inverse S-Box 16x16.
    """
    eff_generations = max(generations, 12)
    ctrl_grid = generate_ca_control_grid(generations=eff_generations, seed=seed)
    sbox_raw = np.array(
        [ca_evolve_byte(x, rule_1, rule_2, eff_generations, ctrl_grid) for x in range(256)],
        dtype=np.int32
    )

    if optimize_nl:
        ca_state = [(seed ^ rule_1 ^ (rule_2 << 8) ^ (i * 29)) & 1 for i in range(16)]
        if sum(ca_state) == 0:
            ca_state[0] = 1

        def next_ca_pair():
            nonlocal ca_state
            for _ in range(6):
                new_st = [0] * 16
                for idx in range(16):
                    l = ca_state[(idx - 1) % 16]
                    c = ca_state[idx]
                    r = ca_state[(idx + 1) % 16]
                    new_st[idx] = wolfram_rule_bit(30 if idx % 2 == 0 else 135, l, c, r)
                ca_state = new_st
            i1 = sum(ca_state[b] << b for b in range(8))
            i2 = sum(ca_state[8 + b] << b for b in range(8))
            return i1, i2

        total_steps = max(opt_steps, 1500)
        best_cost = _ca_optimization_cost(sbox_raw)

        for _ in range(total_steps):
            i, j = next_ca_pair()
            if i == j:
                continue
            sbox_raw[i], sbox_raw[j] = sbox_raw[j], sbox_raw[i]
            new_cost = _ca_optimization_cost(sbox_raw)
            if new_cost <= best_cost:
                best_cost = new_cost
            else:
                sbox_raw[i], sbox_raw[j] = sbox_raw[j], sbox_raw[i]

    # Bangkitkan Matriks Afin 8x8 & Inversnya dari CA
    A, A_inv, c_vec = generate_ca_affine_matrix(seed=seed, rule_a=rule_1, rule_b=rule_2)

    if use_affine:
        x_all = np.arange(256, dtype=np.int32)
        c_init = sum(int(c_vec[b]) << b for b in range(8))
        # Cari konstanta c berbasis CA yang menghilangkan fixed point & opposite fixed point
        chosen_c = c_init
        for offset in range(256):
            cand_c = (c_init ^ offset) & 0xFF
            cand_vec = np.array([(cand_c >> b) & 1 for b in range(8)], dtype=np.int32)
            cand_sbox = apply_affine_transform(sbox_raw, A, cand_vec)
            if np.all(cand_sbox != x_all) and np.all(cand_sbox != (x_all ^ 0xFF)):
                chosen_c = cand_c
                c_vec = cand_vec
                sbox = cand_sbox
                break
        else:
            sbox = apply_affine_transform(sbox_raw, A, c_vec)
    else:
        sbox = sbox_raw.copy()

    inv_sbox = compute_inverse_sbox(sbox)
    x_all = np.arange(256, dtype=np.int32)

    return {
        "sbox": sbox,
        "inv_sbox": inv_sbox,
        "affine_matrix": A,
        "inv_affine_matrix": A_inv,
        "affine_const_vec": c_vec,
        "affine_const_byte": sum(int(c_vec[b]) << b for b in range(8)),
        "fixed_points": int(np.sum(sbox == x_all)),
        "opposite_fixed_points": int(np.sum(sbox == (x_all ^ 0xFF))),
    }


def generate_ca_sbox(
    rule_1: int = 30,
    rule_2: int = 86,
    generations: int = 16,
    seed: int = 42,
    optimize_nl: bool = True,
    opt_steps: int = 2000
) -> np.ndarray:
    """Wrapper kompatibilitas untuk langsung mengembalikan array S-Box 256 elemen."""
    return generate_ca_sbox_with_affine(
        rule_1=rule_1,
        rule_2=rule_2,
        generations=generations,
        seed=seed,
        optimize_nl=optimize_nl,
        opt_steps=opt_steps,
        use_affine=True
    )["sbox"]


# ==============================================================================
# 2. METRIK EVALUASI KRIPTOGRAFI S-BOX
# ==============================================================================
def fwht(a: np.ndarray) -> np.ndarray:
    res = a.astype(np.int64).copy()
    n = len(res)
    h = 1
    while h < n:
        for i in range(0, n, h * 2):
            x = res[i:i + h].copy()
            y = res[i + h:i + 2 * h].copy()
            res[i:i + h] = x + y
            res[i + h:i + 2 * h] = x - y
        h *= 2
    return res


def evaluate_sbox(sbox: np.ndarray) -> dict:
    sbox = np.asarray(sbox, dtype=np.int32)
    x_all = np.arange(256, dtype=np.int32)

    unique_count = len(np.unique(sbox))
    is_bijective = (len(sbox) == 256) and (unique_count == 256) and (np.min(sbox) == 0) and (np.max(sbox) == 255)

    nl_per_bit = []
    for j in range(8):
        f_j = (sbox >> j) & 1
        walsh = fwht(1 - 2 * f_j)
        nl_per_bit.append(128.0 - 0.5 * float(np.max(np.abs(walsh))))

    nl_min = float(np.min(nl_per_bit))
    nl_max = float(np.max(nl_per_bit))
    nl_avg = float(np.mean(nl_per_bit))

    bic_nl_pairs = []
    pair_labels = []
    for j in range(8):
        for k in range(j + 1, 8):
            f_jk = ((sbox >> j) & 1) ^ ((sbox >> k) & 1)
            walsh_jk = fwht(1 - 2 * f_jk)
            bic_nl_pairs.append(128.0 - 0.5 * float(np.max(np.abs(walsh_jk))))
            pair_labels.append(f"b{j}^b{k}")

    bic_nl_min = float(np.min(bic_nl_pairs))
    bic_nl_avg = float(np.mean(bic_nl_pairs))

    sac_matrix = np.zeros((8, 8), dtype=np.float64)
    bic_sac_matrix = np.zeros((8, 28), dtype=np.float64)

    for i in range(8):
        diff_out = sbox[x_all] ^ sbox[x_all ^ (1 << i)]
        for j in range(8):
            sac_matrix[i, j] = np.mean((diff_out >> j) & 1)

        p_idx = 0
        for j in range(8):
            for k in range(j + 1, 8):
                av_jk = ((diff_out >> j) & 1) ^ ((diff_out >> k) & 1)
                bic_sac_matrix[i, p_idx] = np.mean(av_jk)
                p_idx += 1

    sac_avg = float(np.mean(sac_matrix))
    sac_offset = float(np.mean(np.abs(sac_matrix - 0.5)))
    bic_sac_avg = float(np.mean(bic_sac_matrix))

    lat = np.zeros((256, 256), dtype=np.float64)
    for mask_y in range(1, 256):
        masked = sbox & mask_y
        parity_y = np.zeros(256, dtype=np.int32)
        for b in range(8):
            parity_y ^= (masked >> b) & 1
        walsh_y = fwht(1 - 2 * parity_y)
        lat[:, mask_y] = np.abs(walsh_y) / 512.0

    lap = float(np.max(lat[1:, 1:]))

    ddt = np.zeros((256, 256), dtype=np.int32)
    for dx in range(1, 256):
        dy = sbox[x_all] ^ sbox[x_all ^ dx]
        np.add.at(ddt[dx], dy, 1)

    diff_uniformity = int(np.max(ddt[1:, :]))
    dap = float(diff_uniformity / 256.0)

    s_value = float(8.0 * sac_avg)
    s_score = float(np.mean([
        min(nl_avg / 112.0, 1.0),
        min(bic_nl_avg / 112.0, 1.0),
        max(0.0, 1.0 - 2.0 * abs(sac_avg - 0.5)),
        max(0.0, 1.0 - 2.0 * abs(bic_sac_avg - 0.5)),
        max(0.0, 1.0 - (lap - 0.0625) / 0.4375),
        max(0.0, 1.0 - (dap - 0.015625) / 0.25)
    ]) * 100.0)

    return {
        "is_bijective": is_bijective,
        "unique_count": unique_count,
        "NL_min": nl_min,
        "NL_max": nl_max,
        "NL_avg": nl_avg,
        "NL_per_bit": nl_per_bit,
        "BIC_NL_min": bic_nl_min,
        "BIC_NL_avg": bic_nl_avg,
        "BIC_NL_pairs": bic_nl_pairs,
        "pair_labels": pair_labels,
        "SAC": sac_avg,
        "SAC_offset": sac_offset,
        "SAC_matrix": sac_matrix,
        "BIC_SAC": bic_sac_avg,
        "BIC_SAC_matrix": bic_sac_matrix,
        "LAP": lap,
        "LAT": lat,
        "DAP": dap,
        "Diff_Uniformity": diff_uniformity,
        "DDT": ddt,
        "S_VALUE": s_value,
        "S_SCORE": s_score,
    }


# ==============================================================================
# 3. KONVERSI TABEL & VISUALISASI (S-BOX, INVERSE S-BOX, MATRIKS AFIN)
# ==============================================================================
def sbox_to_dataframe(sbox: np.ndarray, hex_format: bool = True) -> pd.DataFrame:
    """Mengonversi S-Box atau Inverse S-Box 256 elemen menjadi tabel 16x16."""
    grid = sbox.reshape(16, 16)
    labels = [f"{i:X}" for i in range(16)]
    if hex_format:
        formatted = np.vectorize(lambda v: f"{v:02X}")(grid)
        return pd.DataFrame(formatted, index=labels, columns=labels)
    return pd.DataFrame(grid, index=labels, columns=labels)


def affine_to_dataframe(matrix: np.ndarray, c_vec: np.ndarray = None) -> pd.DataFrame:
    """Mengonversi Matriks Afin 8x8 (dan opsional vektor konstanta c) ke DataFrame."""
    df = pd.DataFrame(
        matrix.astype(int),
        index=[f"y{i}" for i in range(8)],
        columns=[f"x{j}" for j in range(8)]
    )
    if c_vec is not None:
        df["⊕ c"] = c_vec.astype(int)
    return df


def get_summary_table(metrics: dict) -> pd.DataFrame:
    rows = [
        {"Metrik": "NL (Nonlinearity - Avg / Min)", "Nilai S-Box CA": f"{metrics['NL_avg']:.2f} (Min: {metrics['NL_min']:.0f})", "Referensi Ideal / AES": "112.00 (Maks Teoritis)", "Keterangan": "Ketahanan terhadap kriptanalisis linear"},
        {"Metrik": "BIC-NL (Avg / Min)", "Nilai S-Box CA": f"{metrics['BIC_NL_avg']:.2f} (Min: {metrics['BIC_NL_min']:.0f})", "Referensi Ideal / AES": "112.00", "Keterangan": "Independensi non-linear antar pasangan bit"},
        {"Metrik": "SAC (Strict Avalanche Criterion)", "Nilai S-Box CA": f"{metrics['SAC']:.4f} (Offset: {metrics['SAC_offset']:.4f})", "Referensi Ideal / AES": "0.5000 (AES: 0.5049)", "Keterangan": "Efek longsoran perubahan 1 bit input"},
        {"Metrik": "BIC-SAC", "Nilai S-Box CA": f"{metrics['BIC_SAC']:.4f}", "Referensi Ideal / AES": "0.5000 (AES: 0.5046)", "Keterangan": "Independensi efek longsoran pasangan bit"},
        {"Metrik": "LAP (Linear Approx. Prob.)", "Nilai S-Box CA": f"{metrics['LAP']:.6f}", "Referensi Ideal / AES": "0.062500 (16/256)", "Keterangan": "Bias probabilitas aproksimasi linear maks"},
        {"Metrik": "DAP (Differential Approx. Prob.)", "Nilai S-Box CA": f"{metrics['DAP']:.6f} (DU={metrics['Diff_Uniformity']})", "Referensi Ideal / AES": "0.015625 (4/256)", "Keterangan": "Probabilitas diferensial output maks"},
        {"Metrik": "S-VALUE (Avalanche Sensitivity / Score)", "Nilai S-Box CA": f"{metrics['S_VALUE']:.4f} bit (Skor: {metrics['S_SCORE']:.1f}%)", "Referensi Ideal / AES": "4.0000 bit (100%)", "Keterangan": "Rata-rata bit berubah (8 x SAC) & skor total"},
    ]
    return pd.DataFrame(rows)


def plot_sbox_heatmap(sbox: np.ndarray, title: str = "Matriks S-Box 16×16 Cellular Automata (Hex)", cmap: str = "YlGnBu") -> plt.Figure:
    grid = sbox.reshape(16, 16)
    labels = [f"{i:X}" for i in range(16)]
    annot_hex = np.vectorize(lambda v: f"{v:02X}")(grid)
    fig, ax = plt.subplots(figsize=(10, 7.5))
    sns.heatmap(
        grid, annot=annot_hex, fmt="", cmap=cmap,
        xticklabels=labels, yticklabels=labels,
        cbar_kws={"label": "Nilai Desimal (0 - 255)"},
        linewidths=0.5, linecolor="white", ax=ax
    )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Nibble Rendah (Kolom 0–F)")
    ax.set_ylabel("Nibble Tinggi (Baris 0–F)")
    plt.tight_layout()
    return fig


def plot_affine_matrices(A: np.ndarray, c_vec: np.ndarray, A_inv: np.ndarray) -> plt.Figure:
    """Visualisasi Matriks Afin A (8x8), Vektor Konstanta c (8x1), dan Invers Matriks Afin A^-1 (8x8)."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), gridspec_kw={"width_ratios": [1, 0.28, 1]})

    sns.heatmap(
        A, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=[f"x{j}" for j in range(8)],
        yticklabels=[f"y{i}" for i in range(8)],
        linewidths=1, linecolor="#cbd5e1", ax=axes[0]
    )
    axes[0].set_title("Matriks Afin A (8×8 di GF(2))", fontsize=11.5, fontweight="bold")

    c_byte = sum(int(c_vec[b]) << b for b in range(8))
    sns.heatmap(
        c_vec.reshape(8, 1), annot=True, fmt="d", cmap="Oranges", cbar=False,
        xticklabels=["c"], yticklabels=[f"b{i}" for i in range(8)],
        linewidths=1, linecolor="#cbd5e1", ax=axes[1]
    )
    axes[1].set_title(f"Konstanta c\n(0x{c_byte:02X})", fontsize=11, fontweight="bold")

    sns.heatmap(
        A_inv, annot=True, fmt="d", cmap="Purples", cbar=False,
        xticklabels=[f"y{j}" for j in range(8)],
        yticklabels=[f"x{i}" for i in range(8)],
        linewidths=1, linecolor="#cbd5e1", ax=axes[2]
    )
    axes[2].set_title("Invers Matriks Afin A⁻¹ (8×8 di GF(2))", fontsize=11.5, fontweight="bold")

    plt.tight_layout()
    return fig


def plot_nl_and_bic_nl(metrics: dict) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    bits = [f"f{i}" for i in range(8)]
    nl_vals = metrics["NL_per_bit"]
    bars = axes[0].bar(bits, nl_vals, color="#2563eb", edgecolor="black", alpha=0.88)
    axes[0].axhline(112, color="#dc2626", linestyle="--", linewidth=1.5, label="Ideal / AES (112)")
    axes[0].axhline(metrics["NL_avg"], color="#16a34a", linestyle="-.", linewidth=1.5, label=f"Rata-rata ({metrics['NL_avg']:.2f})")
    for bar, v in zip(bars, nl_vals):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{int(v)}", ha="center", fontsize=9, fontweight="bold")
    axes[0].set_ylim(0, 125)
    axes[0].set_title("Nonlinearity (NL) per Fungsi Boolean Output", fontsize=11.5, fontweight="bold")
    axes[0].legend(loc="lower right")
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)

    axes[1].plot(range(28), metrics["BIC_NL_pairs"], marker="o", color="#7c3aed", linewidth=1.8, markersize=5)
    axes[1].axhline(112, color="#dc2626", linestyle="--", linewidth=1.5, label="Ideal / AES (112)")
    axes[1].axhline(metrics["BIC_NL_avg"], color="#16a34a", linestyle="-.", linewidth=1.5, label=f"Rata-rata ({metrics['BIC_NL_avg']:.2f})")
    axes[1].set_ylim(60, 122)
    axes[1].set_xticks(range(0, 28, 3))
    axes[1].set_xticklabels([metrics["pair_labels"][i] for i in range(0, 28, 3)], rotation=45, fontsize=8.5)
    axes[1].set_title("BIC-NL pada 28 Pasangan Bit Output (fj ⊕ fk)", fontsize=11.5, fontweight="bold")
    axes[1].legend(loc="lower right")
    axes[1].grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    return fig


def plot_sac_and_bic_sac(metrics: dict) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1, 1.55]})
    sns.heatmap(metrics["SAC_matrix"], annot=True, fmt=".3f", cmap="RdBu_r", vmin=0.35, vmax=0.65, center=0.50, xticklabels=[f"Out {j}" for j in range(8)], yticklabels=[f"In {i}" for i in range(8)], ax=axes[0])
    axes[0].set_title(f"Matriks SAC 8×8 (Rata-rata = {metrics['SAC']:.4f})", fontsize=11.5, fontweight="bold")
    sns.heatmap(metrics["BIC_SAC_matrix"], cmap="RdBu_r", vmin=0.35, vmax=0.65, center=0.50, xticklabels=metrics["pair_labels"], yticklabels=[f"In {i}" for i in range(8)], ax=axes[1])
    axes[1].set_xticklabels(metrics["pair_labels"], rotation=60, fontsize=8)
    axes[1].set_title(f"Matriks BIC-SAC 8×28 (Rata-rata = {metrics['BIC_SAC']:.4f})", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    return fig


def plot_ddt_and_lat(metrics: dict) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ddt_sub = metrics["DDT"][1:, :].flatten()
    vals, counts = np.unique(ddt_sub, return_counts=True)
    axes[0].bar(vals.astype(str), counts, color="#ea580c", edgecolor="black", alpha=0.88)
    for idx, (v, c) in enumerate(zip(vals, counts)):
        axes[0].text(idx, c + max(counts) * 0.015, f"{c}", ha="center", fontsize=8.5, fontweight="bold")
    axes[0].set_title(f"Distribusi DDT (Max DU = {metrics['Diff_Uniformity']}, DAP = {metrics['DAP']:.5f})", fontsize=11, fontweight="bold")
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)

    lat_sub = metrics["LAT"][1:, 1:].flatten()
    axes[1].hist(lat_sub, bins=25, color="#0d9488", edgecolor="black", alpha=0.85)
    axes[1].axvline(metrics["LAP"], color="#dc2626", linestyle="--", linewidth=1.8, label=f"LAP Maks = {metrics['LAP']:.5f}")
    axes[1].axvline(0.0625, color="#1d4ed8", linestyle=":", linewidth=1.8, label="AES LAP = 0.06250")
    axes[1].set_title(f"Distribusi Bias Linear LAT (LAP = {metrics['LAP']:.5f})", fontsize=11, fontweight="bold")
    axes[1].legend()
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)
    plt.tight_layout()
    return fig


def plot_radar_comparison(metrics: dict) -> plt.Figure:
    categories = ["NL", "BIC-NL", "SAC", "BIC-SAC", "Ketahanan LAP", "Ketahanan DAP", "S-VALUE"]
    ca_scores = [
        min(metrics["NL_avg"] / 112.0, 1.0),
        min(metrics["BIC_NL_avg"] / 112.0, 1.0),
        max(0.0, 1.0 - 4.0 * abs(metrics["SAC"] - 0.5)),
        max(0.0, 1.0 - 4.0 * abs(metrics["BIC_SAC"] - 0.5)),
        min(0.0625 / max(metrics["LAP"], 1e-6), 1.0),
        min(0.015625 / max(metrics["DAP"], 1e-6), 1.0),
        max(0.0, 1.0 - abs(metrics["S_VALUE"] - 4.0) / 4.0),
    ]
    ideal_scores = [1.0] * len(categories)
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    ca_scores += ca_scores[:1]
    ideal_scores += ideal_scores[:1]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(6.8, 6.2), subplot_kw=dict(polar=True))
    ax.plot(angles, ideal_scores, color="#dc2626", linestyle="--", linewidth=1.8, label="Target Ideal / AES")
    ax.fill(angles, ideal_scores, color="#dc2626", alpha=0.06)
    ax.plot(angles, ca_scores, color="#2563eb", linewidth=2.2, label="S-Box Cellular Automata")
    ax.fill(angles, ca_scores, color="#2563eb", alpha=0.25)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 1.08)
    ax.set_title("Profil Validitas Kriptografi S-Box CA vs Ideal", fontsize=12.5, fontweight="bold", pad=18)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.12))
    plt.tight_layout()
    return fig
