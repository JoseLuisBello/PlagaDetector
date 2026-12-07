"""
Segmentación basada en texturas (Ordinario).

Versión A: características de primer orden
  (media, desviación, skewness, kurtosis, energía, entropía)

Versión B: características de segundo orden (GLCM)
  (contraste, correlación, energía, homogeneidad)

Versión AB: combina ambas + K-Means
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from skimage.feature import graycomatrix, graycoprops
from sklearn.cluster import KMeans
from scipy.stats import skew, kurtosis


def _caracteristicas_primer_orden(gris: np.ndarray, ventana: int = 9) -> np.ndarray:
    """
    Calcula 6 características de primer orden por píxel usando ventana local.
    Retorna array (H, W, 6)
    """
    h, w = gris.shape
    half = ventana // 2
    pad = cv2.copyMakeBorder(gris, half, half, half, half, cv2.BORDER_REFLECT)

    feat = np.zeros((h, w, 6), dtype=np.float32)

    for i in range(h):
        for j in range(w):
            bloque = pad[i:i + ventana, j:j + ventana].astype(np.float32).ravel()
            mu = bloque.mean()
            sigma = bloque.std()
            feat[i, j, 0] = mu
            feat[i, j, 1] = sigma
            if sigma > 1e-5:
                feat[i, j, 2] = skew(bloque)
                feat[i, j, 3] = kurtosis(bloque)
            feat[i, j, 4] = np.sum(bloque ** 2) / bloque.size          # energía
            # Entropía (histograma 16 bins)
            hist, _ = np.histogram(bloque, bins=16, range=(0, 256), density=True)
            hist = hist[hist > 0]
            feat[i, j, 5] = -np.sum(hist * np.log2(hist + 1e-12))

    # Normalizar cada canal a [0, 1]
    for c in range(6):
        canal = feat[:, :, c]
        mn, mx = canal.min(), canal.max()
        feat[:, :, c] = (canal - mn) / (mx - mn + 1e-8)

    return feat


def _caracteristicas_glcm(gris: np.ndarray, ventana: int = 15, paso: int = 3) -> np.ndarray:
    """
    Características de segundo orden (GLCM) con submuestreo para velocidad.
    Retorna array (H, W, 4)
    """
    h, w = gris.shape
    feat = np.zeros((h, w, 4), dtype=np.float32)
    half = ventana // 2
    offsets = [(0, 1), (-1, 1), (-1, 0), (-1, -1)]  # 4 direcciones

    # Submuestreo
    ys = range(0, h, paso)
    xs = range(0, w, paso)
    valores = np.zeros((len(ys), len(xs), 4), dtype=np.float32)

    for ii, i in enumerate(ys):
        for jj, j in enumerate(xs):
            r1, r2 = max(0, i - half), min(h, i + half + 1)
            c1, c2 = max(0, j - half), min(w, j + half + 1)
            bloque = gris[r1:r2, c1:c2]

            # Cuantizar a 16 niveles
            bloque_q = (bloque // 16).astype(np.uint8)

            glcm = graycomatrix(
                bloque_q,
                distances=[1],
                angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                levels=16,
                symmetric=True,
                normed=True,
            )
            contraste = graycoprops(glcm, "contrast").mean()
            correlacion = graycoprops(glcm, "correlation").mean()
            energia = graycoprops(glcm, "energy").mean()
            homogeneidad = graycoprops(glcm, "homogeneity").mean()
            valores[ii, jj] = [contraste, correlacion, energia, homogeneidad]

    # Interpolar a resolución completa
    from scipy.ndimage import zoom
    zoom_y = h / valores.shape[0]
    zoom_x = w / valores.shape[1]
    for c in range(4):
        feat[:, :, c] = zoom(valores[:, :, c], (zoom_y, zoom_x), order=1)

    # Normalizar
    for c in range(4):
        canal = feat[:, :, c]
        mn, mx = canal.min(), canal.max()
        feat[:, :, c] = (canal - mn) / (mx - mn + 1e-8)

    return feat


def segmentar_textura(
    img: np.ndarray,
    version: str = "AB",
    k: int = 3,
    ventana_a: int = 9,
    ventana_b: int = 15,
    mostrar: bool = True,
    guardar_dir: str | None = None,
) -> dict:
    """
    Segmentación por texturas + K-Means.

    version: 'A' | 'B' | 'AB'
    """
    original = img.copy()
    if img.ndim == 3:
        gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gris = img.copy()
        original = cv2.cvtColor(gris, cv2.COLOR_GRAY2BGR)

    resultados = {
        "original": original,
        "gris": gris,
        "version": version,
        "k": k,
    }

    feats = []

    if version.upper() in ("A", "AB"):
        print("Calculando características de primer orden (puede tardar)...")
        featA = _caracteristicas_primer_orden(gris, ventana=ventana_a)
        resultados["featA"] = featA
        feats.append(featA.reshape(-1, featA.shape[2]))

    if version.upper() in ("B", "AB"):
        print("Calculando características GLCM (segundo orden)...")
        featB = _caracteristicas_glcm(gris, ventana=ventana_b, paso=3)
        resultados["featB"] = featB
        feats.append(featB.reshape(-1, featB.shape[2]))

    X = np.hstack(feats)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    print(f"Ejecutando K-Means (k={k}) sobre {X.shape[1]} características...")
    km = KMeans(n_clusters=k, n_init=4, max_iter=100, random_state=42)
    labels = km.fit_predict(X)
    etiquetas = labels.reshape(gris.shape)

    # Elegir cluster de la hoja (mayor área + luminosidad media más baja)
    areas = np.bincount(labels, minlength=k)
    orden = np.argsort(areas)[::-1]
    mejor = orden[0]
    for cand in orden[: min(2, k)]:
        if gris[etiquetas == cand].mean() < gris[etiquetas == mejor].mean():
            mejor = cand

    mask = (etiquetas == mejor).astype(np.uint8) * 255
    # Limpieza
    num, labels_cc, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    limpia = np.zeros_like(mask)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= 1000:
            limpia[labels_cc == i] = 255
    contornos, _ = cv2.findContours(limpia, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(limpia, contornos, -1, 255, thickness=cv2.FILLED)

    segmentada = cv2.bitwise_and(original, original, mask=limpia)

    resultados.update({
        "etiquetas": etiquetas,
        "mascara": limpia,
        "segmentada": segmentada,
        "centroides": km.cluster_centers_,
    })

    if mostrar or guardar_dir:
        _mostrar(resultados, guardar_dir)

    return resultados


def _mostrar(res: dict, guardar_dir: str | None = None):
    if guardar_dir:
        Path(guardar_dir).mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    axes = axes.ravel()

    def show(ax, img, titulo, cmap=None):
        if img.ndim == 2:
            ax.imshow(img, cmap=cmap or "gray")
        else:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(titulo)
        ax.axis("off")

    show(axes[0], res["original"], "Original / Preprocesada")
    show(axes[1], res["etiquetas"], f"Mapa de clusters (k={res['k']})", cmap="tab10")
    show(axes[2], res["mascara"], "Máscara de hoja")
    show(axes[3], res["segmentada"], "Segmentada final")

    fig.suptitle(f"Segmentación por Texturas – Versión {res['version']}", fontsize=13, fontweight="bold")
    plt.tight_layout()

    if guardar_dir:
        fig.savefig(Path(guardar_dir) / f"texturas_{res['version']}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


# ---------- Uso rápido ----------
if __name__ == "__main__":
    import sys
    ruta = sys.argv[1] if len(sys.argv) > 1 else None
    version = sys.argv[2] if len(sys.argv) > 2 else "A"  # A es más rápido
    if ruta is None:
        print("Uso: python texturas.py <ruta_imagen> [A|B|AB]")
        sys.exit(1)

    img = cv2.imread(ruta)
    if img is None:
        raise FileNotFoundError(f"No se pudo leer: {ruta}")

    # Reducir tamaño para acelerar si es muy grande
    h, w = img.shape[:2]
    if max(h, w) > 400:
        escala = 400 / max(h, w)
        img = cv2.resize(img, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
        print(f"Imagen redimensionada a {img.shape[1]}×{img.shape[0]} para velocidad")

    res = segmentar_textura(img, version=version, k=3, mostrar=True,
                            guardar_dir="../resultados/texturas")
    print("Listo. Versión:", res["version"])
