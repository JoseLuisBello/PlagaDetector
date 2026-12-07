"""
Módulo de filtros y transformaciones para preprocesamiento
de imágenes de hojas de plantas (Proyecto PDIIC 2027-A)

Requisitos Primer Parcial:
- Ecualización de histograma y CLAHE
- Filtro estadístico (mediana) para ruido
- Filtros suavizantes (Gaussiano, promedio ponderado)
- Filtros realzantes (Highboost, Laplaciano, Unsharp)
"""

import cv2
import numpy as np


class Filtros:
    """Colección estática de filtros reutilizables."""

    @staticmethod
    def a_gris(img: np.ndarray) -> np.ndarray:
        if img.ndim == 3 and img.shape[2] == 3:
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return img.copy()

    @staticmethod
    def mediana(img: np.ndarray, ksize: int = 3) -> np.ndarray:
        """Filtro de mediana (elimina ruido sal-y-pimienta)."""
        ksize = ksize if ksize % 2 == 1 else ksize + 1
        return cv2.medianBlur(img, ksize)

    @staticmethod
    def gaussiano(img: np.ndarray, sigma: float = 1.0, ksize: int = 5) -> np.ndarray:
        """Suavizado Gaussiano."""
        ksize = ksize if ksize % 2 == 1 else ksize + 1
        return cv2.GaussianBlur(img, (ksize, ksize), sigmaX=sigma)

    @staticmethod
    def promedio_pesado(img: np.ndarray) -> np.ndarray:
        """Núcleo 3×3 ponderado (más peso al centro)."""
        kernel = np.array([[1, 2, 1],
                           [2, 4, 2],
                           [1, 2, 1]], dtype=np.float32) / 16.0
        return cv2.filter2D(img, -1, kernel)

    @staticmethod
    def ecualizacion_histograma(img: np.ndarray) -> np.ndarray:
        """Ecualización global. En color se aplica sobre el canal V (HSV)."""
        if img.ndim == 3 and img.shape[2] == 3:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            hsv[:, :, 2] = cv2.equalizeHist(hsv[:, :, 2])
            return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        return cv2.equalizeHist(img)

    @staticmethod
    def clahe(img: np.ndarray, clip_limit: float = 2.0, tile_size: tuple = (8, 8)) -> np.ndarray:
        """CLAHE (Contrast Limited Adaptive Histogram Equalization)."""
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
        if img.ndim == 3 and img.shape[2] == 3:
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        return clahe.apply(img)

    @staticmethod
    def highboost(img: np.ndarray, A: float = 1.5, sigma: float = 0.8) -> np.ndarray:
        """
        High-boost filtering:
            out = A * original - (A-1) * suavizado
        """
        original = img.astype(np.float32)
        suav = Filtros.gaussiano(img, sigma=sigma).astype(np.float32)
        out = A * original - (A - 1) * suav
        out = np.clip(out, 0, 255).astype(np.uint8)
        return out

    @staticmethod
    def laplaciano4(img: np.ndarray, alpha: float = 1.0) -> np.ndarray:
        """Realce con Laplaciano 4-conectividad."""
        gris = Filtros.a_gris(img).astype(np.float32)
        kernel = np.array([[0, -1, 0],
                           [-1, 4, -1],
                           [0, -1, 0]], dtype=np.float32)
        lap = cv2.filter2D(gris, -1, kernel)
        out = gris + alpha * lap
        out = np.clip(out, 0, 255).astype(np.uint8)
        if img.ndim == 3:
            return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
        return out

    @staticmethod
    def laplaciano8(img: np.ndarray, alpha: float = 0.5) -> np.ndarray:
        """Realce con Laplaciano 8-conectividad."""
        gris = Filtros.a_gris(img).astype(np.float32)
        kernel = np.array([[-1, -1, -1],
                           [-1,  8, -1],
                           [-1, -1, -1]], dtype=np.float32)
        lap = cv2.filter2D(gris, -1, kernel)
        out = gris + alpha * lap
        out = np.clip(out, 0, 255).astype(np.uint8)
        if img.ndim == 3:
            return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
        return out

    @staticmethod
    def unsharp(img: np.ndarray, radio: float = 1.5, cantidad: float = 1.0) -> np.ndarray:
        """Unsharp masking (realce de nitidez) usando OpenCV."""
        # Implementación con OpenCV (más predecible con uint8)
        blur = cv2.GaussianBlur(img, (0, 0), radio)
        out = cv2.addWeighted(img, 1.0 + cantidad, blur, -cantidad, 0)
        return out
