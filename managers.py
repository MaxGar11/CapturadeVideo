import cv2
import numpy as np
import time

class CaptureManager:
    def __init__(self, capture, previewWindowManager=None, shouldMirrorPreview=False):
        # 'capture' objeto cv2.VideoCapture que accede a la cámara.
        self.previewWindowManager = previewWindowManager   # Controla la ventana de previsualización.
        self.shouldMirrorPreview = shouldMirrorPreview     # Si True, modo selfie

        # Variables internas de estado.
        self._capture = capture
        self._channel = 0
        self._enteredFrame = False
        self._frame = None
        self._imageFilename = None
        self._videoFilename = None
        self._videoEncoding = None
        self._videoWriter = None

        # Control de tiempo y FPS estimado.
        self._startTime = None
        self._framesElapsed = 0
        self._fpsEstimate = None

    @property
    def channel(self):
        return self._channel

    @channel.setter
    def channel(self, value):
        # Cambia el canal de captura (útil para cámaras con múltiples streams).
        if self._channel != value:
            self._channel = value
            self._frame = None


    @property
    def frame(self):
        # Devuelve el fotograma actual capturado.
        # retrieve() obtiene la imagen del búfer de la cámara.
        if self._enteredFrame and self._frame is None:
            _, self._frame = self._capture.retrieve(self._channel)
        return self._frame


    @property
    def isWritingImage(self):
        # Indica si se guardará una imagen en el siguiente frame.
        return self._imageFilename is not None

    @property
    def isWritingVideo(self):
        # Indica si se está grabando video actualmente.
        return self._videoFilename is not None


    def enterFrame(self):
        """Captura el siguiente fotograma, si existe."""
        # Verifica que no haya un frame pendiente por liberar.
        assert not self._enteredFrame, "previous enterFrame() had no matching exitFrame()"
        if self._capture is not None:
            # grab() captura el frame en búfer (sin decodificarlo aún).
            self._enteredFrame = self._capture.grab()

    def exitFrame(self):
        """Muestra, guarda y libera el fotograma actual."""
        if self.frame is None:
            # Si no hay frame, no hace nada.
            self._enteredFrame = False
            return

        if self._framesElapsed == 0:
            self._startTime = time.time()
        else:
            timeElapsed = time.time() - self._startTime
            self._fpsEstimate = self._framesElapsed / timeElapsed
        self._framesElapsed += 1

        if self.previewWindowManager is not None:
            if self.shouldMirrorPreview:
                # np.fliplr() invierte la imagen horizontalmente.
                mirroredFrame = np.fliplr(self._frame).copy()
                self.previewWindowManager.show(mirroredFrame)
            else:
                self.previewWindowManager.show(self._frame)

        if self.isWritingImage:
            # cv2.imwrite() guarda la imagen actual a disco.
            cv2.imwrite(self._imageFilename, self._frame)
            self._imageFilename = None  # Solo guarda una vez.

        self._writeVideoFrame()

        self._frame = None
        self._enteredFrame = False


    def writeImage(self, filename):
        """Solicita que se guarde el siguiente frame como imagen."""
        self._imageFilename = filename

    def startWritingVideo(self, filename, encoding=cv2.VideoWriter_fourcc(*'XVID')):
        """Inicia la grabación de video."""
        self._videoFilename = filename
        self._videoEncoding = encoding

    def stopWritingVideo(self):
        """Detiene la grabación de video."""
        self._videoFilename = None
        self._videoEncoding = None
        self._videoWriter = None


    def _writeVideoFrame(self):
        # Si no se está grabando, salir.
        if not self.isWritingVideo:
            return

        # Si aún no existe el objeto VideoWriter, inicializarlo.
        if self._videoWriter is None:
            fps = self._capture.get(cv2.CAP_PROP_FPS)  # FPS reportado por la cámara.
            if fps == 0.0:
                # Si la cámara no reporta FPS, se estima después de algunos frames.
                if self._framesElapsed < 20:
                    return
                else:
                    fps = self._fpsEstimate or 30.0  # Valor por defecto: 30 fps.

            # Tamaño del video (ancho x alto).
            size = (
                int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            )

            # Crea el escritor de video (codec, FPS, tamaño).
            self._videoWriter = cv2.VideoWriter(
                self._videoFilename, self._videoEncoding, fps, size
            )

        # Escribe el frame actual al archivo de video.
        self._videoWriter.write(self._frame)


class WindowManager:
    def __init__(self, windowName, keypressCallback=None):
        self.keypressCallback = keypressCallback   # Función a ejecutar cuando se presiona una tecla.
        self._windowName = windowName
        self._isWindowCreated = False

    @property
    def isWindowCreated(self):
        # Indica si la ventana de OpenCV está activa.
        return self._isWindowCreated

    def createWindow(self):
        # Crea la ventana con el nombre especificado.
        cv2.namedWindow(self._windowName)
        self._isWindowCreated = True

    def show(self, frame):
        # Muestra un fotograma en la ventana.
        cv2.imshow(self._windowName, frame)

    def destroyWindow(self):
        # Cierra la ventana y marca su estado como destruido.
        cv2.destroyWindow(self._windowName)
        self._isWindowCreated = False

    def processEvents(self):
        # Espera brevemente por una tecla presionada (1 ms).
        keycode = cv2.waitKey(1)
        # Si se detectó una tecla y hay una función asociada, se llama.
        if self.keypressCallback is not None and keycode != -1:
            keycode &= 0xFF  # Normaliza el valor de la tecla (por compatibilidad).
            self.keypressCallback(keycode)
