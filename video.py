import cv2
from managers import WindowManager, CaptureManager
import filters


class Cameo:
    def __init__(self):
        # Inicializa la ventana y la captura
        self._windowManager = WindowManager('Cameo', self.onKeypress)
        self._captureManager = CaptureManager(cv2.VideoCapture(0), self._windowManager, True)

        # Lista de filtros disponibles
        # El primero (None) representa “Sin filtro”
        self._filters = [
            None,
            filters.recolorRC,
            filters.recolorRGV,
            filters.recolorCMV,
            filters.strokeEdges,
            filters.SharpenFilter(),
            filters.FindEdgesFilter(),
            filters.BlurFilter(),
            filters.EmbossFilter(),
            filters.BGRPortraCurveFilter(),
            filters.BGRProviaCurveFilter(),
            filters.BGRVelviaCurveFilter(),
            filters.BGRCrossProcessCurveFilter()
        ]

        self._filter_index = 0  # Índice del filtro actual
        self._filter_name = "Sin filtro"  # Nombre mostrado en pantalla

    # --------------------------------------------------------
    def run(self):
        """Bucle principal de captura y visualización."""
        self._windowManager.createWindow()
        print("Presiona [Tab] para cambiar filtro, [Espacio] para guardar imagen, [ESC] para salir.")

        while self._windowManager.isWindowCreated:
            self._captureManager.enterFrame()
            frame = self._captureManager.frame

            if frame is not None:
                filter_obj = self._filters[self._filter_index]

                # Aplica el filtro actual
                if filter_obj is None:
                    self._filter_name = "Sin filtro"
                elif callable(filter_obj):
                    dst = frame.copy()
                    filter_obj(frame, dst)
                    frame[:] = dst
                    self._filter_name = filter_obj.__name__
                else:
                    filter_obj.apply(frame, frame)
                    self._filter_name = type(filter_obj).__name__

            self._captureManager.exitFrame()
            self._windowManager.processEvents()

    # --------------------------------------------------------
    def onKeypress(self, keycode):
        """Maneja eventos del teclado."""
        if keycode == 32:  # Espacio
            self._captureManager.writeImage('capture.png')
            print("Imagen guardada como capture.png")

        elif keycode == 9:  # Tab → cambia filtro
            self._filter_index = (self._filter_index + 1) % len(self._filters)
            filter_obj = self._filters[self._filter_index]

            if filter_obj is None:
                filter_name = "Sin filtro"
            elif callable(filter_obj):
                filter_name = filter_obj.__name__
            else:
                filter_name = type(filter_obj).__name__

            print(f"Filtro actual: {filter_name}")

        elif keycode == 27:  # ESC → salir
            print("Saliendo...")
            self._windowManager.destroyWindow()


# --------------------------------------------------------
if __name__ == "__main__":
    Cameo().run()
