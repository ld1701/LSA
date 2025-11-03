"""
Captura de Videos de Entrenamiento LSA
Graba múltiples muestras de cada seña
"""

import cv2
import os
from datetime import datetime

class LSATrainingCapture:
    def __init__(self, output_dir='training_videos'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
    def capture_sign(self, sign_name, num_samples=10):
        """
        Captura múltiples videos de la misma seña
        """
        # Crear directorio para esta seña
        sign_dir = os.path.join(self.output_dir, sign_name)
        os.makedirs(sign_dir, exist_ok=True)
        
        cap = cv2.VideoCapture(0, cv2.CAP_MSMF)

        if not cap.isOpened():
            print("❌ Error: No se pudo abrir la cámara")
            return
   
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 3840)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 2160)
        cap.set(cv2.CAP_PROP_ZOOM, 0)

        width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        print(f"ℹ️ Resolución de cámara establecida a: {int(width)}x{int(height)}")
        
        sample = 0
        while sample < num_samples:
            print(f"\n📹 Grabando '{sign_name}' - Muestra {sample + 1}/{num_samples}")
            print("Presiona ESPACIO para empezar a grabar")
            print("Presiona ESPACIO nuevamente para detener")
            print("Presiona R para repetir esta muestra")
            print("Presiona Q para salir")
            
            recording = False
            frames = []
            frame_count = 0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Flip horizontal para efecto espejo
                frame = cv2.flip(frame, 1)   
                h, w = frame.shape[:2]
                
                # Crear overlay
                overlay = frame.copy()
                
                # Fondo superior
                cv2.rectangle(overlay, (0, 0), (w, 140), (0, 0, 0), -1)
                frame = cv2.addWeighted(overlay, 0.5, frame, 0.5, 0)
                
                # Estado de grabación
                if recording:
                    cv2.putText(frame, "GRABANDO", (10, 40), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
                    
                    # Indicador de grabación (círculo rojo)
                    cv2.circle(frame, (w-40, 40), 20, (0, 0, 255), -1)
                    
                    # Contador de frames
                    cv2.putText(frame, f"Frames: {frame_count}", (10, 90),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    
                    frames.append(frame.copy())
                    frame_count += 1
                else:
                    cv2.putText(frame, "PRESIONA ESPACIO", (10, 40), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                # Info de la seña
                cv2.putText(frame, f"Seña: {sign_name}", (10, 120), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # Progreso
                progress_text = f"Muestra {sample + 1}/{num_samples}"
                cv2.putText(frame, progress_text, (w-250, 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # Fondo inferior para instrucciones
                cv2.rectangle(overlay, (0, h-60), (w, h), (0, 0, 0), -1)
                frame = cv2.addWeighted(overlay, 0.5, frame, 0.5, 0)
                
                # Instrucciones
                cv2.putText(frame, "ESPACIO: Grabar/Parar | R: Repetir | Q: Salir", 
                           (10, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                
                # Mostrar
                cv2.imshow('LSA - Captura de Entrenamiento', frame)
                
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord(' '):  # Espacio
                    if not recording:
                        recording = True
                        frames = []
                        frame_count = 0
                        print("🔴 Grabando...")
                    else:
                        recording = False
                        print(f"⏹️  Detenido: {len(frames)} frames")
                        
                        # Verificar duración mínima
                        if len(frames) >= 15:  # Mínimo ~0.5 segundos a 30fps
                            self.save_video(frames, sign_dir, sample)
                            sample += 1
                            break
                        else:
                            print("⚠️  Video muy corto (mínimo 15 frames), intenta de nuevo")
                
                elif key == ord('r'):  # Repetir
                    print("🔄 Repitiendo esta muestra...")
                    recording = False
                    frames = []
                    frame_count = 0
                
                elif key == ord('q'):  # Salir
                    cap.release()
                    cv2.destroyAllWindows()
                    return False
        
        cap.release()
        cv2.destroyAllWindows()
        print(f"\n✅ Completado! {num_samples} videos guardados en {sign_dir}")
        return True
    
    def save_video(self, frames, output_dir, sample_num):
        """
        Guarda los frames como video MP4
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"sample_{sample_num:02d}_{timestamp}.mp4"
        filepath = os.path.join(output_dir, filename)
        
        height, width = frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(filepath, fourcc, 30.0, (width, height))
        
        for frame in frames:
            out.write(frame)
        
        out.release()
        print(f"💾 Guardado: {filepath}")
    
    def batch_capture(self, signs_list, samples_per_sign=10):
        """
        Captura múltiples señas en secuencia
        """
        print("="*60)
        print("🎥 SISTEMA DE CAPTURA LSA")
        print("="*60)
        print(f"\nSeñas a grabar: {len(signs_list)}")
        print(f"Muestras por seña: {samples_per_sign}")
        print(f"Total de videos: {len(signs_list) * samples_per_sign}")
        
        print("\n📋 Lista de señas:")
        for i, sign in enumerate(signs_list, 1):
            print(f"  {i}. {sign}")
        
        print("\n" + "="*60)
        print("INSTRUCCIONES:")
        print("="*60)
        print("1. Posiciónate frente a la cámara")
        print("2. Presiona ESPACIO para iniciar la grabación")
        print("3. Haz la seña durante 1-2 segundos")
        print("4. Presiona ESPACIO nuevamente para detener")
        print("5. Repite para cada muestra")
        print("\nTIPS:")
        print("- Varía ligeramente el ángulo en cada muestra")
        print("- Mantén buena iluminación")
        print("- Usa fondo simple si es posible")
        print("- Haz movimientos claros y naturales")
        print("="*60 + "\n")
        
        input("Presiona ENTER para comenzar...")
        
        for i, sign in enumerate(signs_list, 1):
            print(f"\n{'='*60}")
            print(f"SEÑA {i}/{len(signs_list)}: {sign.upper()}")
            print("="*60)
            
            input(f"Prepárate para grabar '{sign}'. Presiona ENTER cuando estés listo...")
            
            success = self.capture_sign(sign, samples_per_sign)
            
            if not success:
                print("\n⚠️  Captura cancelada por el usuario")
                break
            
            if i < len(signs_list):
                print(f"\n✅ Seña '{sign}' completada!")
                input("Presiona ENTER para continuar con la siguiente seña...")
        
        print("\n" + "="*60)
        print("✅ CAPTURA COMPLETA")
        print("="*60)
        print(f"\nVideos guardados en: {self.output_dir}/")
        print("\n📝 Próximo paso: Procesar videos con process_videos.py")


# Ejecutar
if __name__ == "__main__":
    capturer = LSATrainingCapture()
    
    # ===================================
    # PERSONALIZA TU LISTA DE SEÑAS AQUÍ
    # ===================================
    
    # Ejemplo 1: Señas básicas
    basic_signs = [
        "hola",
        "chau",
        "gracias",
        "por_favor",
        "si",
        "no",
        "bien",
        "mal"
    ]
    
    # Ejemplo 2: Números del 0 al 10
    numbers = [
        "cero", "uno", "dos", "tres", "cuatro",
        "cinco", "seis", "siete", "ocho", "nueve", "diez"
    ]
    
    # Ejemplo 3: Alfabeto LSA (solo algunas letras)
    alphabet = [
        "a", "b", "c", "d", "e",
        "f", "g", "h", "i", "l"
    ]
    
    # ===================================
    # SELECCIONA QUÉ CONJUNTO USAR
    # ===================================
    
    print("🎯 Selecciona el conjunto de señas a capturar:\n")
    print("1. Señas básicas (8 señas)")
    print("2. Números 0-10 (11 señas)")
    print("3. Alfabeto parcial (10 letras)")
    print("4. Personalizado (ingresar manual)")
    
    choice = input("\nOpción [1-4]: ").strip()
    
    if choice == '1':
        signs_to_capture = basic_signs
    elif choice == '2':
        signs_to_capture = numbers
    elif choice == '3':
        signs_to_capture = alphabet
    elif choice == '4':
        print("\nIngresa las señas separadas por comas:")
        custom_input = input("> ")
        signs_to_capture = [s.strip() for s in custom_input.split(',')]
    else:
        print("⚠️  Opción inválida, usando señas básicas")
        signs_to_capture = basic_signs
    
    # Número de muestras por seña
    print("\n¿Cuántas muestras por seña?")
    num_samples = int(input("Muestras [10]: ") or "10")
    
    # Iniciar captura
    capturer.batch_capture(signs_to_capture, num_samples)


