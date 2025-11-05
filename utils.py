import numpy as np


# ==========================================================
# Herramientas de tablas de búsqueda (LookUp Tables, LUT)
# ==========================================================

def createLookupArray(func, length=256):
    """
    Crea un arreglo de búsqueda (lookup table) de longitud 'length'
    aplicando una función 'func' sobre cada índice [0, length-1].

    Parámetros:
        func   : función que mapea intensidades (por ejemplo, una curva)
        length : tamaño del arreglo, normalmente 256 (niveles de 0 a 255)
    """
    if func is None:
        return None

    lookup_array = np.empty((length,), dtype=np.uint8)
    for i in range(length):
        # Aplica la función y recorta valores fuera de rango
        f_value = np.clip(func(i), 0, length - 1)
        lookup_array[i] = f_value
    return lookup_array


def applyLookupArray(lookup_array, src, dst):
    """
    Aplica un arreglo de búsqueda (lookup table) a una imagen o canal.

    Parámetros:
        lookup_array : tabla con valores mapeados (LUT)
        src          : imagen/canal de entrada
        dst          : imagen/canal de salida (modificada en el lugar)
    """
    if lookup_array is None:
        return
    dst[:] = lookup_array[src]


def createFlatView(array):
    """
    Devuelve una vista 1D (aplanada) del arreglo.
    Permite recorrer o modificar una imagen como vector sin copiar datos.
    """
    return array.reshape(-1)


# ==========================================================
# Herramientas para curvas y funciones compuestas
# ==========================================================

def createCurveFunc(points):
    """
    Genera una función de interpolación lineal (curva)
    a partir de una lista de puntos (x, y).

    Ejemplo:
        points = [(0, 0), (128, 150), (255, 255)]
        f = createCurveFunc(points)
        f(100) -> devuelve el valor interpolado
    """
    if points is None:
        return None

    # Separa los valores X (entrada) e Y (salida)
    xp, yp = zip(*points)
    # np.interp genera interpolación entre los puntos definidos
    return lambda x: np.interp(x, xp, yp)


def createCompositeFunc(func0, func1):
    """
    Crea una función compuesta f(g(x)) a partir de dos funciones.

    Si una de las dos es None, devuelve la otra.
    """
    if func0 is None:
        return func1
    if func1 is None:
        return func0
    return lambda x: func0(func1(x))


# ==========================================================
# Funciones de utilidad general
# ==========================================================

def isGray(image):
    """
    Determina si una imagen es en escala de grises.
    Retorna True si tiene solo un canal.
    """
    return len(image.shape) == 2 or image.shape[2] == 1


def ensureColor(image):
    """
    Convierte una imagen en escala de grises a BGR si es necesario.
    Retorna la misma imagen si ya es color.
    """
    if isGray(image):
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image
