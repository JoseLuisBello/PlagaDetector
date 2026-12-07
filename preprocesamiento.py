"""
Preprocesamiento de imágenes de hojas.
Aplica varias combinaciones de filtros y permite elegir la mejor.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from filtros import Filtros


def asegurar_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:  # RGBA
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def combinacion_1(img: np.ndarray) -> dict:
    """
    Pipeline completo: ruido → contraste → suavizado → realce.
    Ideal para hojas con ruido y lesiones moderadas.
    """
    f = Filtros
    paso1 = f.mediana(img, 3)
    paso2 = f.clahe(paso1, clip_limit=2.0, tile_size=(8, 8))
    paso3 = f.gaussiano(paso2, sigma=0.8)
    final = f.highboost(paso3, A=1.4, sigma=0.7)
    return {
        "nombre": "C1: Mediana → CLAHE → Gaussiano → Highboost",
        "descripcion": "Pipeline completo. Bueno para ruido y lesiones moderadas.",
        "pasos": {"1_mediana": paso1, "2_clahe": paso2, "3_gaussiano": paso3},
        "final": final,
    }


def combinacion_2(img: np.ndarray) -> dict:
    """
    Preservación de micro-lesiones.
    Ideal para scab, black rot, leaf mold.
    """
    f = Filtros
    paso1 = f.mediana(img, 3)
    paso2 = f.ecualizacion_histograma(paso1)
    final = f.highboost(paso2, A=1.2, sigma=0.6)
    return {
        "nombre": "C2: Mediana → Ecualización → Highboost",
        "descripcion": "Preserva detalles finos. Recomendada para micro-lesiones.",
        "pasos": {"1_mediana": paso1, "2_ecualizacion": paso2},
        "final": final,
    }


def combinacion_3(img: np.ndarray) -> dict:
    """
    Contorno fuerte + aislamiento de textura.
    Ideal para late blight, powdery mildew.
    """
    f = Filtros
    paso1 = f.promedio_pesado(img)
    paso2 = f.clahe(paso1, clip_limit=2.5, tile_size=(8, 8))
    paso3 = f.mediana(paso2, 3)
    final = f.laplaciano4(paso3, alpha=1.0)
    return {
        "nombre": "C3: Promedio pesado → CLAHE → Mediana → Laplaciano",
        "descripcion": "Realza contornos. Útil para segmentación posterior.",
        "pasos": {"1_promedio": paso1, "2_clahe": paso2, "3_mediana": paso3},
        "final": final,
    }


def combinacion_4(img: np.ndarray) -> dict:
    """Unsharp masking suave (buena generalidad)."""
    f = Filtros
    paso1 = f.mediana(img, 3)
    paso2 = f.clahe(paso1, clip_limit=1.5, tile_size=(8, 8))
    # Unsharp con OpenCV (más control)
    blur = cv2.GaussianBlur(paso2, (0, 0), 1.2)
    final = cv2.addWeighted(paso2, 1.0 + 0.8, blur, -0.8, 0)
    return {
        "nombre": "C4: Mediana → CLAHE → Unsharp",
        "descripcion": "Realce clásico de nitidez. Buena generalidad.",
        "pasos": {"1_mediana": paso1, "2_clahe": paso2},
        "final": final,
    }


def aplicar_todas(img: np.ndarray, mostrar: bool = True, guardar_dir: str | None = None) -> dict:
    """
    Ejecuta las 4 combinaciones y devuelve un diccionario con resultados.
    """
    img = asegurar_bgr(img)
    resultados = {
        "original": img,
        "combinaciones": [
            combinacion_1(img),
            combinacion_2(img),
            combinacion_3(img),
            combinacion_4(img),
        ],
    }
    # Recomendación por defecto (C2 suele preservar mejor las lesiones)
    resultados["recomendada"] = resultados["combinaciones"][1]
    resultados["recomendada_idx"] = 1

    if mostrar or guardar_dir:
        _mostrar_combinaciones(resultados, guardar_dir)

    return resultados


def _mostrar_combinaciones(res: dict, guardar_dir: str | None = None):
    if guardar_dir:
        Path(guardar_dir).mkdir(parents=True, exist_ok=True)

    for i, c in enumerate(res["combinaciones"], 1):
        pasos = list(c["pasos"].items()) + [("FINAL", c["final"])]
        n = len(pasos)
        cols = min(3, n)
        rows = (n + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
        if rows == 1 and cols == 1:
            axes = np.array([[axes]])
        elif rows == 1:
            axes = axes[np.newaxis, :]
        elif cols == 1:
            axes = axes[:, np.newaxis]

        for idx, (nombre, imagen) in enumerate(pasos):
            r, c_idx = divmod(idx, cols)
            ax = axes[r, c_idx]
            if imagen.ndim == 2:
                ax.imshow(imagen, cmap="gray")
            else:
                ax.imshow(cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB))
            titulo = "RESULTADO FINAL" if nombre == "FINAL" else nombre
            color = "red" if nombre == "FINAL" else "black"
            ax.set_title(titulo, color=color, fontweight="bold" if nombre == "FINAL" else "normal")
            ax.axis("off")

        # Ocultar ejes vacíos
        for idx in range(n, rows * cols):
            r, c_idx = divmod(idx, cols)
            axes[r, c_idx].axis("off")

        fig.suptitle(c["nombre"], fontsize=12, fontweight="bold")
        plt.tight_layout()

        if guardar_dir:
            fig.savefig(Path(guardar_dir) / f"combinacion_{i}.png", dpi=150, bbox_inches="tight")
        if not guardar_dir:
            plt.show()
        else:
            plt.close(fig)


# ---------- Uso rápido ----------
if __name__ == "__main__":
    import sys
    ruta = sys.argv[1] if len(sys.argv) > 1 else None
    if ruta is None:
        print("Uso: python preprocesamiento.py <ruta_imagen>")
        sys.exit(1)

    img = cv2.imread(ruta)
    if img is None:
        raise FileNotFoundError(f"No se pudo leer: {ruta}")

    res = aplicar_todas(img, mostrar=True, guardar_dir="../resultados/preprocesamiento")
    print("Combinación recomendada:", res["recomendada"]["nombre"])
