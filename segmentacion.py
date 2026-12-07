"""
Segmentación de imágenes de hojas.
Implementa los métodos del Segundo Parcial:
- Detector de bordes de Canny
- Umbralización Global
- Umbralización de Otsu
- K-Means
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.cluster import KMeans


def canny(img: np.ndarray, low: float = 50, high: float = 150, sigma: float = 1.0) -> dict:
    """Detector de bordes de Canny."""
    if img.ndim == 3:
        gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gris = img.copy()

    # Suavizado previo controlado por sigma
    ksize = max(3, int(2 * round(3 * sigma) + 1))
    gris_blur = cv2.GaussianBlur(gris, (ksize, ksize), sigma)

    bordes = cv2.Canny(gris_blur, low, high)
    mascara = cv2.morphologyEx(bordes, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    mascara = cv2.dilate(mascara, np.ones((3, 3), np.uint8), iterations=1)

    return {
        "bordes": bordes,
        "mascara": mascara,
        "parametros": {"low": low, "high": high, "sigma": sigma},
    }


def umbral_global(img: np.ndarray, umbral: float | None = None) -> dict:
    """Umbralización global fija o automática simple."""
    if img.ndim == 3:
        gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gris = img.copy()

    if umbral is None:
        # Estimación simple: percentil 40 (hojas suelen ser más oscuras)
        umbral = np.percentile(gris, 40)

    _, mask = cv2.threshold(gris, umbral, 255, cv2.THRESH_BINARY_INV)

    # Heurística de polaridad
    if np.mean(gris[mask > 0]) > np.mean(gris[mask == 0]):
        mask = cv2.bitwise_not(mask)

    mask = _limpiar_mascara(mask)
    segmentada = cv2.bitwise_and(img, img, mask=mask) if img.ndim == 3 else cv2.bitwise_and(img, img, mask=mask)

    return {
        "mascara": mask,
        "umbral": float(umbral),
        "segmentada": segmentada,
    }


def otsu(img: np.ndarray) -> dict:
    """Umbralización de Otsu (un umbral)."""
    if img.ndim == 3:
        gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gris = img.copy()

    umbral, mask = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Heurística de polaridad
    if np.mean(gris[mask > 0]) > np.mean(gris[mask == 0]):
        mask = cv2.bitwise_not(mask)

    mask = _limpiar_mascara(mask)
    segmentada = cv2.bitwise_and(img, img, mask=mask) if img.ndim == 3 else mask

    return {
        "mascara": mask,
        "umbral": float(umbral),
        "segmentada": segmentada,
    }


def kmeans_color(img: np.ndarray, k: int = 3, espacio: str = "lab") -> dict:
    """
    Segmentación por K-Means en espacio de color.
    espacio: 'bgr' | 'lab' | 'hsv'
    """
    original = img.copy()
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    if espacio.lower() == "lab":
        datos = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    elif espacio.lower() == "hsv":
        datos = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    else:
        datos = img

    h, w, c = datos.shape
    X = datos.reshape(-1, c).astype(np.float32)

    km = KMeans(n_clusters=k, n_init=5, max_iter=150, random_state=42)
    labels = km.fit_predict(X)
    etiquetas = labels.reshape(h, w)

    # Elegir el cluster de la hoja (menor luminosidad promedio + área razonable)
    areas = np.bincount(labels, minlength=k)
    orden = np.argsort(areas)[::-1]

    mejor = orden[0]
    for cand in orden[: min(2, k)]:
        media_l = X[labels == cand, 0].mean()
        if media_l < X[labels == mejor, 0].mean():
            mejor = cand

    mask = (etiquetas == mejor).astype(np.uint8) * 255
    mask = _limpiar_mascara(mask, min_area=800)
    segmentada = cv2.bitwise_and(original, original, mask=mask)

    return {
        "mascara": mask,
        "etiquetas": etiquetas,
        "centroides": km.cluster_centers_,
        "k": k,
        "espacio": espacio,
        "segmentada": segmentada,
    }


def _limpiar_mascara(mask: np.ndarray, min_area: int = 500) -> np.ndarray:
    """Elimina componentes pequeños y rellena agujeros."""
    # Componentes conectados
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    limpia = np.zeros_like(mask)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            limpia[labels == i] = 255

    # Rellenar agujeros
    contornos, _ = cv2.findContours(limpia, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(limpia, contornos, -1, 255, thickness=cv2.FILLED)
    return limpia


def aplicar_todos(img: np.ndarray, mostrar: bool = True, guardar_dir: str | None = None,
                  params: dict | None = None) -> dict:
    """
    Ejecuta Canny, Global, Otsu y K-Means y devuelve resultados.
    """
    params = params or {}
    resultados = {"original": img}

    resultados["canny"] = canny(
        img,
        low=params.get("canny_low", 50),
        high=params.get("canny_high", 150),
        sigma=params.get("canny_sigma", 1.0),
    )
    resultados["global"] = umbral_global(img, umbral=params.get("global_umbral"))
    resultados["otsu"] = otsu(img)
    resultados["kmeans"] = kmeans_color(
        img,
        k=params.get("kmeans_k", 3),
        espacio=params.get("kmeans_espacio", "lab"),
    )

    if mostrar or guardar_dir:
        _mostrar(resultados, guardar_dir)

    return resultados


def _mostrar(res: dict, guardar_dir: str | None = None):
    if guardar_dir:
        Path(guardar_dir).mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    axes = axes.ravel()

    def mostrar(ax, img, titulo):
        if img is None:
            ax.axis("off")
            return
        if img.ndim == 2:
            ax.imshow(img, cmap="gray")
        else:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(titulo)
        ax.axis("off")

    mostrar(axes[0], res["original"], "Original / Preprocesada")
    mostrar(axes[1], res["canny"]["bordes"], "Canny (bordes)")
    mostrar(axes[2], res["otsu"]["segmentada"], f"Otsu (T={res['otsu']['umbral']:.1f})")
    mostrar(axes[3], res["global"]["segmentada"], f"Global (T={res['global']['umbral']:.1f})")
    mostrar(axes[4], res["kmeans"]["segmentada"],
            f"K-Means (k={res['kmeans']['k']}, {res['kmeans']['espacio']})")
    mostrar(axes[5], res["kmeans"]["mascara"], "Máscara K-Means")

    fig.suptitle("Resultados de Segmentación", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if guardar_dir:
        fig.savefig(Path(guardar_dir) / "segmentacion_comparacion.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


# ---------- Uso rápido ----------
if __name__ == "__main__":
    import sys
    ruta = sys.argv[1] if len(sys.argv) > 1 else None
    if ruta is None:
        print("Uso: python segmentacion.py <ruta_imagen>")
        sys.exit(1)

    img = cv2.imread(ruta)
    if img is None:
        raise FileNotFoundError(f"No se pudo leer: {ruta}")

    res = aplicar_todos(img, mostrar=True, guardar_dir="../resultados/segmentacion")
    print("Otsu umbral:", res["otsu"]["umbral"])
    print("K-Means clusters:", res["kmeans"]["k"])
