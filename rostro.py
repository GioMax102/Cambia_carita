import cv2
import mediapipe as mp
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import threading
import time

# Inicializar MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Configuración de Face Mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Cargar las imágenes (reemplaza con las rutas de tus imágenes)
try:
    # Cargar imágenes
    img_default = cv2.imread('serio.png')
    img_lengua = cv2.imread('lengua.png') 
    img_sorprendido = cv2.imread('sorpresa.png')
    
    # Verificar que las imágenes se cargaron correctamente
    if img_default is None:
        print("Error: No se pudo cargar imagen_default.jpg")
        exit()
    if img_lengua is None:
        print("Error: No se pudo cargar imagen_lengua.jpg")
        exit()
    if img_sorprendido is None:
        print("Error: No se pudo cargar imagen_sorprendido.jpg")
        exit()
        
    # Convertir de BGR a RGB para matplotlib
    img_default = cv2.cvtColor(img_default, cv2.COLOR_BGR2RGB)
    img_lengua = cv2.cvtColor(img_lengua, cv2.COLOR_BGR2RGB)
    img_sorprendido = cv2.cvtColor(img_sorprendido, cv2.COLOR_BGR2RGB)
    
    print("Imágenes cargadas correctamente")
    
except Exception as e:
    print(f"Error cargando imágenes: {e}")
    print("Asegúrate de tener las imágenes en la misma carpeta:")
    print("- imagen_default.jpg")
    print("- imagen_lengua.jpg") 
    print("- imagen_sorprendido.jpg")
    exit()

# Variables globales para comunicación entre hilos
current_expression = "default"
expression_lock = threading.Lock()
update_required = False

def detectar_expresion(landmarks, frame_shape):
    """
    Detecta expresiones faciales basado en los landmarks
    """
    h, w = frame_shape[:2]
    
    # Obtener landmarks importantes para la boca
    # Puntos clave de la boca (índices de MediaPipe Face Mesh)
    labio_superior = landmarks[13]  # Parte superior del labio
    labio_inferior = landmarks[14]  # Parte inferior del labio
    comisura_izq = landmarks[61]    # Esquina izquierda de la boca
    comisura_der = landmarks[291]   # Esquina derecha de la boca
    
    # Puntos para detección de lengua (interior de la boca)
    interior_boca_superior = landmarks[0]   # Parte superior interior
    interior_boca_inferior = landmarks[17]  # Parte inferior interior
    
    # Calcular métricas
    # Apertura vertical de boca
    apertura_boca_vertical = abs(labio_superior.y - labio_inferior.y) * h
    
    # Apertura horizontal de boca
    apertura_boca_horizontal = abs(comisura_izq.x - comisura_der.x) * w
    
    # Detección de lengua (cuando la boca está abierta y hay movimiento interior)
    lengua_detectada = False
    if apertura_boca_vertical > 15:  # Si la boca está suficientemente abierta
        # Verificar si hay movimiento que sugiera lengua fuera
        movimiento_interior = abs(interior_boca_superior.y - interior_boca_inferior.y) * h
        if movimiento_interior > 10:  # Umbral para detectar lengua
            lengua_detectada = True
    
    # Umbrales ajustables
    UMBRAL_BOCA_CERRADA = 10
    UMBRAL_BOCA_ABIERTA = 25
    UMBRAL_BOCA_MUY_ABIERTA = 35
    
    # Lógica de detección mejorada
    if lengua_detectada and apertura_boca_vertical > UMBRAL_BOCA_ABIERTA:
        return "lengua"
    elif apertura_boca_vertical > UMBRAL_BOCA_MUY_ABIERTA and apertura_boca_horizontal > 50:
        return "sorprendido"
    elif apertura_boca_vertical < UMBRAL_BOCA_CERRADA:
        return "serio"
    else:
        return "default"

def procesar_camara():
    global current_expression, update_required
    
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
    while True:
        success, frame = cap.read()
        if not success:
            print("Error cámara")
            continue
            
        frame = cv2.flip(frame, 1)
        
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)
        
        expresion_detectada = "default"
        
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                # Dibujar landmarks en el frame
                """
                mp_drawing.draw_landmarks(
                    image=frame,
                    landmark_list=face_landmarks,
                    connections=mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()
                )
                """                
                # Detectar expresión
                landmarks = face_landmarks.landmark
                expresion_detectada = detectar_expresion(landmarks, frame.shape)
        
        # Actualizar expresión global si cambió
        with expression_lock:
            if current_expression != expresion_detectada:
                current_expression = expresion_detectada
                update_required = True
        
        # Mostrar información en el frame
        cv2.putText(frame, f"Expresion: {expresion_detectada}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Mostrar frame de la cámara
        cv2.imshow('Camara', frame)
        
        # Salir con 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

def mostrar_imagenes():
    global current_expression, update_required
    
    # Crear figura de matplotlib
    plt.ion()  # Modo interactivo
    fig, ax = plt.subplots(figsize=(10, 8))
    fig.canvas.manager.set_window_title('Imágenes')
    
    # Mostrar imagen inicial
    img_display = ax.imshow(img_default)
    ax.set_title("Expresión default", fontsize=16, fontweight='bold')
    ax.axis('off')
    plt.tight_layout()
    
    try:
        while True:
            with expression_lock:
                expresion_actual = current_expression
                necesita_actualizar = update_required
                update_required = False
            
            if necesita_actualizar:
                # Seleccionar imagen según la expresión
                if expresion_actual == "lengua":
                    imagen_mostrar = img_lengua
                    titulo = "Sacando la lengua"
                elif expresion_actual == "sorprendido":
                    imagen_mostrar = img_sorprendido
                    titulo = "Sorpresa"
                elif expresion_actual == "serio":
                    imagen_mostrar = img_default
                    titulo = "Expresión seria"
                else:
                    imagen_mostrar = img_default
                    titulo = "Expresión normal"
                
                # Actualizar la imagen y título
                img_display.set_data(imagen_mostrar)
                ax.set_title(f"Expresión: {titulo}", fontsize=16, fontweight='bold')
                
                # Redibujar la figura
                fig.canvas.draw()
                fig.canvas.flush_events()
                
                print(f"Expresión cambiada a: {expresion_actual}")
            
            time.sleep(0.1)  # Pequeña pausa para no sobrecargar la CPU
            
    except Exception as e:
        print(f"Error en ventana de imágenes: {e}")

if __name__ == "__main__":
    print("Iniciando...")
    print("Expresiones detectadas: serio, lengua fuera, sorprendido")
    print("-" * 50)
    
    # Crear y ejecutar hilos
    camara_thread = threading.Thread(target=procesar_camara)
    imagenes_thread = threading.Thread(target=mostrar_imagenes)
    
    camara_thread.daemon = True
    imagenes_thread.daemon = True
    
    try:
        camara_thread.start()
        time.sleep(2)  
        imagenes_thread.start()
        
        while True:
            time.sleep(1)
            
    except KeyboardInterrupt:
        print("\nCerrando aplicación...")
    except Exception as e:
        print(f"Error: {e}")