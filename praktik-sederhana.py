
# ==========================================
# PRAKTIK SEDERHANA ANN
# MENGENALI ANGKA TULISAN TANGAN
# ==========================================

# 1. Import library
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
import matplotlib.pyplot as plt

# 2. Mengambil dataset
digits = load_digits()

X = digits.data / 16.0
y = digits.target

print("Jumlah gambar:", len(X))
print("Piksel per gambar:", X.shape[1])

# 3. Membagi data latihan dan pengujian
X_latih, X_uji, y_latih, y_uji = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Ukuran X_latih:", X_latih.shape)
print("Ukuran y_latih:", y_latih.shape)
print("Variasi angka:", sorted(set(y_latih)))

# 4. Membuat model ANN
model = MLPClassifier(
    hidden_layer_sizes=(32,),
    max_iter=500,
    random_state=42
)

# 5. Melatih model
print("\nSedang melatih model ANN...")
model.fit(X_latih, y_latih)
print("Pelatihan selesai!")

# 6. Menghitung akurasi
print("\nAkurasi data latih:",
      round(model.score(X_latih, y_latih), 3))

print("Akurasi data uji:",
      round(model.score(X_uji, y_uji), 3))

# 7. Melakukan prediksi 10 gambar
tebakan = model.predict(X_uji[:10])

print("\nHasil prediksi:", tebakan)
print("Jawaban asli  :", y_uji[:10])

for i in range(10):
    status = "BENAR" if tebakan[i] == y_uji[i] else "SALAH"

    print(
        f"Gambar {i+1}: "
        f"Asli {y_uji[i]} | "
        f"Tebakan {tebakan[i]} -> {status}"
    )

# 8. Menampilkan visualisasi hasil prediksi
fig, axes = plt.subplots(2, 5, figsize=(10, 5))

for ax, gambar, asli, tebak in zip(
    axes.ravel(),
    X_uji[:10],
    y_uji[:10],
    tebakan
):
    ax.imshow(gambar.reshape(8, 8), cmap="gray_r")

    ax.set_title(
        f"Asli {asli} | Tebak {tebak}",
        color="green" if asli == tebak else "red"
    )

    ax.axis("off")

# 9. Menyimpan dan menampilkan gambar
plt.tight_layout()
plt.savefig("hasil_tebakan.png")

print("\nGambar berhasil disimpan: hasil_tebakan.png")

plt.show()
