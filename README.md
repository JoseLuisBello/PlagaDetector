# Procesamiento de imágenes de plantas para detección de plagas  
**Proyecto PDIIC – Curso 2027-A**  
Ingeniería en Computación – Dra. Verónica Rodríguez López

---

## 1. Descripción del conjunto de datos

| Elemento                        | Valor                                      |
|--------------------------------|--------------------------------------------|
| **Nombre**                     | New Plant Diseases Dataset                 |
| **Fuente**                     | [Kaggle – vipoooool](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset) |
| **Formato**                    | JPG                                        |
| **Escala de color**            | RGB                                        |
| **Tamaño típico**              | 256 × 256 px                               |
| **Número total de imágenes**   | ≈ 87 000                                   |
| **Número de categorías**       | 38 (14 especies × enfermedades + sanas)    |
| **División**                   | Entrenamiento ≈ 80 % / Validación ≈ 20 %   |
| **Test adicional**             | 33 imágenes                                |

### Categorías de ejemplo (las de la imagen de referencia)
- Apple___Apple_scab  
- Apple___Black_rot  
- Blueberry___healthy  
- Cherry_(including_sour)___healthy  
- Peach___healthy  
- Potato___Late_blight  
- Squash___Powdery_mildew  
- Tomato___Leaf_Mold  

---

## 2. Estructura del proyecto

```
PlantasDetector/
├── codigo/
│   ├── filtros.py              # Todos los filtros (mediana, CLAHE, highboost…)
│   ├── preprocesamiento.py     # 4 combinaciones de filtros
│   ├── segmentacion.py         # Canny, Global, Otsu, K-Means
│   ├── texturas.py             # Texturas 1er y 2º orden + K-Means
│   └── main.py                 # Pipeline completo
├── resultados_lote/                 # Se generan al ejecutar
│   ├── preprocesamiento/
│   ├── segmentacion/
│   └── texturas/
├── requirements.txt
└── README.md
```

---

## 3. Instalación

```bash
cd plant_disease_project
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux:
source venv/bin/activate

pip install -r requirements.txt
```

---

## 4. Uso rápido

```bash
cd codigo

# ============================================================
# PIPELINE COMPLETO SOBRE UNA CARPETA (recomendado)
# ============================================================
# Recibe una carpeta, procesa TODAS las imágenes y genera:
#   *_Preprocesamiento.png
#   *_Segmentacion.png
#   *_Texturizada.png
# + clasificación de complejidad + CSV resumen

python main.py ../imagenes A
python main.py ../imagenes AB ../mis_resultados

# Solo preprocesamiento de una imagen
python preprocesamiento.py ruta/a/tu/hoja.jpg

# Solo segmentación clásica
python segmentacion.py ruta/a/tu/hoja.jpg

# Solo texturas (A = primer orden, B = GLCM, AB = ambas)
python texturas.py ruta/a/tu/hoja.jpg A
```

### Salida del main.py

```
resultados_lote/
├── 01_Preprocesamiento/
│   ├── hoja1_Preprocesamiento.png
│   ├── hoja1_combinaciones/     <- C1, C2, C3, C4 individuales
│   └── ...
├── 02_Segmentacion/
│   ├── hoja1_Segmentacion.png
│   ├── hoja1_mascara.png
│   └── ...
├── 03_Texturizado/
│   ├── hoja1_Texturizada.png
│   └── ...
├── 04_Resumen/
│   └── hoja1_resumen.png        <- montaje Original | Prep | Seg | Tex
└── resumen_procesamiento.csv    <- tabla para la presentación
```

---

## 5. Qué implementa cada parcial

### Primer Parcial – Descripción y preprocesamiento
- Descripción completa del dataset (tabla arriba).
- **Filtros implementados**:
  - Ecualización de histograma + CLAHE
  - Filtro estadístico: **Mediana**
  - Suavizantes: Gaussiano, Promedio ponderado
  - Realzantes: Highboost, Laplaciano 4/8, Unsharp
- **4 combinaciones** listas para comparar y elegir la mejor.

### Segundo Parcial – Segmentación
- Detector de bordes de **Canny**
- Umbralización **Global**
- Umbralización de **Otsu** (un umbral)
- **K-Means** en espacio LAB / HSV / BGR

### Ordinario – Texturas
- **Versión A**: características de primer orden (media, std, skewness, kurtosis, energía, entropía)
- **Versión B**: características de segundo orden (GLCM: contraste, correlación, energía, homogeneidad)
- **Versión AB**: combinación de ambas + K-Means

---

## 6. Clasificación automática de complejidad

El `main.py` analiza cada imagen y la clasifica en:

| Nivel   | Criterios principales                          | Combinación elegida | Segmentación |
|---------|------------------------------------------------|---------------------|--------------|
| **baja**  | Bajo contraste, fondo uniforme, hoja limpia | C1 (pipeline suave) | Otsu         |
| **media** | Contraste moderado o lesiones visibles         | C2 (preserva detalles) | Otsu      |
| **alta**  | Alto contraste, muchas texturas/lesiones       | C3 (realza contornos) | K-Means   |

Esto cumple el requisito del documento: *“Clasificación de las imágenes de acuerdo a su complejidad para identificar la hoja de la planta”*.

---

## 7. Recomendaciones manuales (si quieres forzar)

| Tipo de imagen                         | Combinación de preprocesamiento | Método de segmentación sugerido      |
|----------------------------------------|---------------------------------|--------------------------------------|
| Micro-lesiones (scab, black rot, mold) | **C2** (Mediana → Ecualización → Highboost) | Otsu o K-Means LAB                  |
| Lesiones grandes / mildiu              | **C3** (Promedio → CLAHE → Laplaciano)     | Canny + relleno o Texturas A        |
| Hojas sanas / bajo contraste           | **C1** o **C4**                            | K-Means o Texturas AB               |
| Ruido alto                             | **C1** (incluye mediana + gaussiano)       | Otsu después de C1                  |

---

## 8. Referencias sugeridas (para el apartado de Referencias)

1. New Plant Diseases Dataset – Kaggle  
   https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset  
2. OpenCV Documentation – Image Filtering & Segmentation  
3. Gonzalez & Woods – *Digital Image Processing* (3rd / 4th ed.)  
4. scikit-image – Gray-Level Co-occurrence Matrix  
5. PlantVillage original dataset (base del New Plant Diseases Dataset)

---

## 9. Notas

- Las características de textura (especialmente GLCM) son computacionalmente costosas. El código reduce automáticamente el tamaño de la imagen si es muy grande.
- Se pueden cambiar los parámetros de Canny, k de K-Means, clipLimit de CLAHE, etc. directamente en las funciones o pasando un diccionario `params` a `aplicar_todos`.
