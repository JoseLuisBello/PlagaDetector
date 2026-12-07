"""
Pipeline completo para una CARPETA de imágenes de hojas.

Flujo:
  1. Lee todas las imágenes de la carpeta de entrada
  2. Preprocesamiento  → guarda con sufijo _Preprocesamiento
  3. Segmentación      → parte de las preprocesadas → guarda con sufijo _Segmentacion
  4. Texturizado       → parte de las segmentadas   → guarda con sufijo _Texturizada

Además:
  - Clasifica la complejidad de cada imagen (baja / media / alta)
  - Genera un resumen visual y un CSV para la presentación
"""

import cv2
import sys
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from preprocesamiento import aplicar_todas
from segmentacion import aplicar_todos as segmentar
from texturas import segmentar_textura


# Extensiones válidas
EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def clasificar_complejidad(img: np.ndarray) -> dict:
    """
    Clasifica la complejidad de la imagen para identificar la hoja.
    Criterios:
      - Contraste (std de grises)
      - Entropía (riqueza de información)
      - Número estimado de regiones de color

    Retorna: nivel (baja|media|alta), contraste, entropia, motivo
    """
    if img.ndim == 3:
        gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gris = img.copy()

    contraste = float(gris.std())

    # Entropía
    hist = cv2.calcHist([gris], [0], None, [256], [0, 256]).ravel()
    hist = hist / (hist.sum() + 1e-12)
    hist = hist[hist > 0]
    entropia = float(-np.sum(hist * np.log2(hist)))

    # Estimación de regiones (rápida)
    small = cv2.resize(img, (64, 64)) if img.ndim == 3 else cv2.resize(gris, (64, 64))
    if small.ndim == 2:
        small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    datos = small.reshape(-1, 3).astype(np.float32)
    criterios = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, _ = cv2.kmeans(datos, 4, None, criterios, 3, cv2.KMEANS_PP_CENTERS)
    areas = np.bincount(labels.ravel(), minlength=4)
    regiones_significativas = int(np.sum(areas > (64 * 64 * 0.08)))

    # Decisión
    score = 0
    if contraste > 45:
        score += 1
    if contraste > 65:
        score += 1
    if entropia > 6.5:
        score += 1
    if entropia > 7.2:
        score += 1
    if regiones_significativas >= 3:
        score += 1

    if score <= 1:
        nivel = "baja"
        motivo = "Bajo contraste / fondo uniforme / hoja limpia"
    elif score <= 3:
        nivel = "media"
        motivo = "Contraste moderado o lesiones visibles"
    else:
        nivel = "alta"
        motivo = "Alto contraste, muchas texturas o lesiones complejas"

    return {
        "nivel": nivel,
        "contraste": round(contraste, 1),
        "entropia": round(entropia, 2),
        "regiones": regiones_significativas,
        "motivo": motivo,
        "score": score,
    }


def elegir_combinacion_por_complejidad(nivel: str) -> int:
    """
    Según la complejidad se elige la combinación de preprocesamiento.
    0 → C1, 1 → C2, 2 → C3, 3 → C4
    """
    if nivel == "baja":
        return 0          # C1 pipeline completo (suave)
    elif nivel == "media":
        return 1          # C2 preserva micro-lesiones
    else:
        return 2          # C3 realza contornos (alta complejidad)


def procesar_carpeta(
    carpeta_entrada: str | Path,
    carpeta_salida: str | Path | None = None,
    version_textura: str = "A",
    max_lado: int = 512,
):
    entrada = Path(carpeta_entrada)
    if not entrada.is_dir():
        raise NotADirectoryError(f"No es una carpeta válida: {entrada}")

    if carpeta_salida is None:
        carpeta_salida = entrada.parent / f"{entrada.name}_resultados"
    salida = Path(carpeta_salida)
    salida.mkdir(parents=True, exist_ok=True)

    # Subcarpetas por etapa
    dir_prep = salida / "01_Preprocesamiento"
    dir_seg = salida / "02_Segmentacion"
    dir_tex = salida / "03_Texturizado"
    dir_resumen = salida / "04_Resumen"
    for d in (dir_prep, dir_seg, dir_tex, dir_resumen):
        d.mkdir(parents=True, exist_ok=True)

    # Listar imágenes
    archivos = sorted(
        [p for p in entrada.iterdir() if p.suffix.lower() in EXTENSIONES]
    )
    if not archivos:
        raise FileNotFoundError(f"No se encontraron imágenes en: {entrada}")

    print(f"Carpeta de entrada : {entrada.resolve()}")
    print(f"Carpeta de salida  : {salida.resolve()}")
    print(f"Imágenes detectadas: {len(archivos)}")
    print(f"Versión texturas   : {version_textura}")
    print("-" * 60)

    registros = []  # para el CSV resumen

    for idx, ruta in enumerate(archivos, 1):
        nombre_base = ruta.stem
        print(f"\n[{idx}/{len(archivos)}] {ruta.name}")

        img = cv2.imread(str(ruta))
        if img is None:
            print("  ADVERTENCIA: No se pudo leer, se omite")
            continue

        # Redimensionar si es muy grande (acelera todo el pipeline)
        h, w = img.shape[:2]
        if max(h, w) > max_lado:
            escala = max_lado / max(h, w)
            img = cv2.resize(img, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
            print(f"  Redimensionada a {img.shape[1]}x{img.shape[0]}")

        # --------------------------------------------------
        # 0. Clasificar complejidad
        # --------------------------------------------------
        comp = clasificar_complejidad(img)
        print(f"  Complejidad: {comp['nivel'].upper()}  "
              f"(contraste={comp['contraste']}, entropia={comp['entropia']}) -> {comp['motivo']}")

        # --------------------------------------------------
        # 1. PREPROCESAMIENTO
        # --------------------------------------------------
        res_prep = aplicar_todas(img, mostrar=False, guardar_dir=None)
        idx_comb = elegir_combinacion_por_complejidad(comp["nivel"])
        elegida = res_prep["combinaciones"][idx_comb]
        img_prep = elegida["final"]

        nombre_prep = f"{nombre_base}_Preprocesamiento.png"
        ruta_prep = dir_prep / nombre_prep
        cv2.imwrite(str(ruta_prep), img_prep)
        print(f"  OK Preprocesamiento -> {nombre_prep}  ({elegida['nombre']})")

        # Guardar también las 4 combinaciones (útil para la presentación)
        dir_comb = dir_prep / f"{nombre_base}_combinaciones"
        dir_comb.mkdir(exist_ok=True)
        for i, c in enumerate(res_prep["combinaciones"], 1):
            cv2.imwrite(str(dir_comb / f"C{i}.png"), c["final"])

        # --------------------------------------------------
        # 2. SEGMENTACIÓN (sobre la preprocesada)
        # --------------------------------------------------
        res_seg = segmentar(img_prep, mostrar=False, guardar_dir=None)

        # Elegimos el método según complejidad
        if comp["nivel"] == "alta":
            mascara = res_seg["kmeans"]["mascara"]
            metodo_seg = "K-Means"
            img_seg = res_seg["kmeans"]["segmentada"]
        else:
            # baja y media → Otsu suele funcionar bien después del preprocesado
            mascara = res_seg["otsu"]["mascara"]
            metodo_seg = "Otsu"
            img_seg = res_seg["otsu"]["segmentada"]

        nombre_seg = f"{nombre_base}_Segmentacion.png"
        ruta_seg = dir_seg / nombre_seg
        cv2.imwrite(str(ruta_seg), img_seg)

        # Guardar también la máscara binaria
        cv2.imwrite(str(dir_seg / f"{nombre_base}_mascara.png"), mascara)
        print(f"  OK Segmentacion    -> {nombre_seg}  (metodo: {metodo_seg})")

        # --------------------------------------------------
        # 3. TEXTURIZADO (sobre la segmentada)
        # --------------------------------------------------
        # Usamos la imagen segmentada (fondo negro) para que la textura
        # se concentre solo en la hoja
        img_para_tex = img_seg.copy()

        res_tex = segmentar_textura(
            img_para_tex,
            version=version_textura,
            k=3,
            mostrar=False,
            guardar_dir=None,
        )
        img_tex = res_tex["segmentada"]
        mascara_tex = res_tex["mascara"]

        nombre_tex = f"{nombre_base}_Texturizada.png"
        ruta_tex = dir_tex / nombre_tex
        cv2.imwrite(str(ruta_tex), img_tex)
        cv2.imwrite(str(dir_tex / f"{nombre_base}_mascara_textura.png"), mascara_tex)
        print(f"  OK Texturizado     -> {nombre_tex}  (version {version_textura})")

        # --------------------------------------------------
        # Resumen visual por imagen (para la presentación)
        # --------------------------------------------------
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        titulos = ["Original", "Preprocesada", "Segmentada", "Texturizada"]
        imagenes = [img, img_prep, img_seg, img_tex]

        for ax, im, tit in zip(axes, imagenes, titulos):
            if im.ndim == 2:
                ax.imshow(im, cmap="gray")
            else:
                ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            ax.set_title(tit, fontsize=11)
            ax.axis("off")

        fig.suptitle(
            f"{nombre_base}  |  Complejidad: {comp['nivel'].upper()}  |  "
            f"Preproc: C{idx_comb+1}  |  Seg: {metodo_seg}  |  Tex: {version_textura}",
            fontsize=12, fontweight="bold",
        )
        plt.tight_layout()
        fig.savefig(dir_resumen / f"{nombre_base}_resumen.png", dpi=140, bbox_inches="tight")
        plt.close(fig)

        # Registro para CSV
        registros.append({
            "archivo": ruta.name,
            "complejidad": comp["nivel"],
            "contraste": comp["contraste"],
            "entropia": comp["entropia"],
            "motivo": comp["motivo"],
            "combinacion_preproc": elegida["nombre"],
            "metodo_segmentacion": metodo_seg,
            "version_textura": version_textura,
            "preprocesada": nombre_prep,
            "segmentada": nombre_seg,
            "texturizada": nombre_tex,
        })

    # --------------------------------------------------
    # CSV resumen
    # --------------------------------------------------
    if registros:
        csv_path = salida / "resumen_procesamiento.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=registros[0].keys())
            writer.writeheader()
            writer.writerows(registros)

        # Contar complejidades
        conteo = {"baja": 0, "media": 0, "alta": 0}
        for r in registros:
            conteo[r["complejidad"]] += 1

        print("\n" + "=" * 60)
        print("RESUMEN FINAL")
        print("=" * 60)
        print(f"Total imagenes procesadas : {len(registros)}")
        print(f"  Complejidad baja        : {conteo['baja']}")
        print(f"  Complejidad media       : {conteo['media']}")
        print(f"  Complejidad alta        : {conteo['alta']}")
        print(f"\nResultados guardados en  : {salida.resolve()}")
        print(f"  01_Preprocesamiento/    -> imagenes *_Preprocesamiento.png")
        print(f"  02_Segmentacion/        -> imagenes *_Segmentacion.png")
        print(f"  03_Texturizado/         -> imagenes *_Texturizada.png")
        print(f"  04_Resumen/             -> montajes por imagen")
        print(f"  resumen_procesamiento.csv")
        print("=" * 60)
    else:
        print("No se procesó ninguna imagen.")

    return salida


# ------------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso:")
        print("  python main.py <carpeta_imagenes> [A|B|AB] [carpeta_salida]")
        print()
        print("Ejemplo:")
        print("  python main.py ../imagenes A")
        print("  python main.py ../imagenes AB ../mis_resultados")
        sys.exit(1)

    carpeta_in = sys.argv[1]
    version = sys.argv[2] if len(sys.argv) > 2 else "A"
    carpeta_out = sys.argv[3] if len(sys.argv) > 3 else None

    procesar_carpeta(carpeta_in, carpeta_out, version_textura=version)
