"""
LSA Real-Time Predictor
Traducción de señas en tiempo real usando webcam
"""

import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from tensorflow import keras
import pickle
import json
from collections import deque
import pyttsx3
from datetime import datetime
import os

class LSARealtimePredictor:
    def __init__(self, model_path='models/lsa_model.h5', 
                 encoder_path='models/label_encoder.pkl',
                 stats_path='models/normalization_stats.json'):
        
        print("🚀 Inicializando LSA Real-Time Predictor...\n")
        
        # Verificar archivos
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"❌ Modelo no encontrado: {model_path}")
        if not os.path.exists(encoder_path):
            raise FileNotFoundError(f"❌ Encoder no encontrado: {encoder_path}")
        if not os.path.exists(stats_path):
            raise FileNotFoundError(f"❌ Stats no encontrados: {stats_path}")
        
        # Cargar modelo
        print("📂 Cargando modelo...")
        self.model = keras.models.load_model(model_path)
        
        with open(encoder_path, 'rb') as f:
            self.label_encoder = pickle.load(f)
        
        # Cargar estadísticas de normalización
        with open(stats_path, 'r') as f:
            stats = json.load(f)
            self.mean = np.array(stats['mean'])
            self.std = np.array(stats['std'])
        
        print(f"  ✅ Modelo cargado: {len(self.label_encoder.classes_)} señas")
        print(f"  📋 Señas disponibles: {', '.join(self.label_encoder.classes_)}")
        
        # MediaPipe
        print("\n🤚 Inicializando MediaPipe...")
        self.mp_hands = mp.solutions.hands
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        print("  ✅ MediaPipe listo")
        
        # Text-to-Speech
        print("\n🔊 Inicializando TTS...")
        try:
            self.tts_engine = pyttsx3.init()
            self.tts_engine.setProperty('rate', 150)
            self.tts_available = True
            print("  ✅ TTS listo")
        except Exception as e:
            self.tts_available = False
            print(f"  ⚠️  TTS no disponible: {e}")
        
        # Buffer de frames para secuencia
        self.sequence_length = 30
        self.frame_buffer = deque(maxlen=self.sequence_length)
        
        # Para suavizar predicciones
        self.prediction_buffer = deque(maxlen=5)
        self.last_prediction = ""
        self.prediction_count = 0
        self.min_confidence = 0.6
        
        # Traducción acumulada
        self.translated_text = []
        self.last_spoken_time = datetime.now()
        
        print("\n✅ Inicialización completa!\n")
    
    def extract_landmarks(self, frame):
        """
        Extrae landmarks de un frame
        """
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        landmarks_data = {
            'hands': [],
            'pose': None
        }
        
        # Detectar manos
        hands_results = self.hands.process(frame_rgb)
        if hands_results.multi_hand_landmarks:
            for hand_landmarks in hands_results.multi_hand_landmarks:
                hand_points = []
                for landmark in hand_landmarks.landmark:
                    hand_points.extend([landmark.x, landmark.y, landmark.z])
                landmarks_data['hands'].append(hand_points)
        
        # Detectar pose
        pose_results = self.pose.process(frame_rgb)
        if pose_results.pose_landmarks:
            pose_points = []
            relevant_indices = [0, 11, 12, 13, 14, 15, 16, 23, 24]
            for idx in relevant_indices:
                landmark = pose_results.pose_landmarks.landmark[idx]
                pose_points.extend([landmark.x, landmark.y, landmark.z, landmark.visibility])
            landmarks_data['pose'] = pose_points
        
        return landmarks_data, hands_results, pose_results
    
    def flatten_landmarks(self, landmarks):
        """
        Convierte landmarks a vector (igual que en entrenamiento)
        """
        vector = []
        
        # Manos (2 slots)
        for i in range(2):
            if i < len(landmarks['hands']):
                vector.extend(landmarks['hands'][i])
            else:
                vector.extend([0.0] * 63)
        
        # Pose
        if landmarks['pose']:
            vector.extend(landmarks['pose'])
        else:
            vector.extend([0.0] * 36)
        
        return np.array(vector)
    
    def predict_sign(self):
        """
        Predice la seña actual del buffer
        """
        if len(self.frame_buffer) < self.sequence_length:
            return None, 0.0
        
        # Convertir buffer a secuencia
        sequence = np.array(list(self.frame_buffer))
        
        # Normalizar
        sequence = (sequence - self.mean) / self.std
        
        # Añadir batch dimension
        sequence = np.expand_dims(sequence, axis=0)
        
        # Predecir
        predictions = self.model.predict(sequence, verbose=0)
        
        predicted_class = np.argmax(predictions[0])
        confidence = predictions[0][predicted_class]
        predicted_label = self.label_encoder.inverse_transform([predicted_class])[0]
        
        return predicted_label, confidence
    
    def smooth_prediction(self, prediction, confidence):
        """
        Suaviza predicciones para evitar cambios bruscos
        """
        if confidence < self.min_confidence:
            return None
        
        self.prediction_buffer.append(prediction)
        
        # Verificar si hay consistencia
        if len(self.prediction_buffer) >= 3:
            most_common = max(set(self.prediction_buffer), key=list(self.prediction_buffer).count)
            count = list(self.prediction_buffer).count(most_common)
            
            if count >= 3:  # Al menos 3 de 5 predicciones iguales
                return most_common
        
        return None
    
    def speak_text(self, text):
        """
        Convierte texto a voz
        """
        if not self.tts_available:
            return
        
        # Evitar hablar muy seguido
        time_diff = (datetime.now() - self.last_spoken_time).total_seconds()
        if time_diff < 2:  # Mínimo 2 segundos entre palabras
            return
        
        try:
            self.tts_engine.say(text)
            self.tts_engine.runAndWait()
            self.last_spoken_time = datetime.now()
        except Exception as e:
            print(f"⚠️  Error TTS: {e}")
    
    def draw_info(self, frame, prediction, confidence):
        """
        Dibuja información en el frame
        """
        h, w = frame.shape[:2]
        
        # Fondo semi-transparente superior
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 150), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
        
        # Predicción actual
        if prediction and confidence > self.min_confidence:
            color = (0, 255, 0) if confidence > 0.8 else (0, 255, 255)
            cv2.putText(frame, f"Seña: {prediction.upper()}", (10, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
            cv2.putText(frame, f"Confianza: {confidence:.1%}", (10, 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        else:
            cv2.putText(frame, "Esperando seña...", (10, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 100), 2)
        
        # Buffer status
        buffer_pct = len(self.frame_buffer) / self.sequence_length
        bar_width = int(300 * buffer_pct)
        cv2.rectangle(frame, (10, 110), (10 + bar_width, 130), (0, 255, 0), -1)
        cv2.rectangle(frame, (10, 110), (310, 130), (255, 255, 255), 2)
        cv2.putText(frame, f"{int(buffer_pct*100)}%", (320, 125),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Fondo inferior para texto traducido
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h-100), (w, h), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
        
        # Texto traducido (últimas 5 palabras)
        if self.translated_text:
            text = " ".join(self.translated_text[-5:])
            cv2.putText(frame, f"Traduccion: {text}", (10, h-50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        else:
            cv2.putText(frame, "Traduccion: (vacio)", (10, h-50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (150, 150, 150), 2)
        
        # Instrucciones
        cv2.putText(frame, "ESPACIO: Agregar | C: Limpiar | Q: Salir", (10, h-15),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        return frame
    
    def run(self):
        """
        Ejecuta el predictor en tiempo real
        """
        print("🎥 Iniciando cámara...")
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Error: No se pudo abrir la cámara")
            return
        
        print("\n✅ Cámara lista!")
        print("\n" + "="*60)
        print("CONTROLES:")
        print("  ESPACIO: Confirmar y agregar palabra a la traducción")
        print("  C: Limpiar traducción")
        print("  Q: Salir")
        print("="*60 + "\n")
        
        current_prediction = None
        current_confidence = 0.0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Flip para efecto espejo
                frame = cv2.flip(frame, 1)
                
                # Extraer landmarks
                landmarks, hands_results, pose_results = self.extract_landmarks(frame)
                
                # Dibujar landmarks en el frame
                if hands_results.multi_hand_landmarks:
                    for hand_landmarks in hands_results.multi_hand_landmarks:
                        self.mp_drawing.draw_landmarks(
                            frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS,
                            self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                            self.mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2)
                        )
                
                # Solo procesar si detectamos manos
                if landmarks['hands']:
                    # Convertir a vector
                    frame_vector = self.flatten_landmarks(landmarks)
                    self.frame_buffer.append(frame_vector)
                    
                    # Predecir si tenemos suficientes frames
                    if len(self.frame_buffer) == self.sequence_length:
                        pred, conf = self.predict_sign()
                        
                        # Suavizar predicción
                        smooth_pred = self.smooth_prediction(pred, conf)
                        
                        if smooth_pred:
                            current_prediction = smooth_pred
                            current_confidence = conf
                
                # Dibujar interfaz
                frame = self.draw_info(frame, current_prediction, current_confidence)
                
                # Mostrar
                cv2.imshow('LSA Traductor - Real Time', frame)
                
                # Controles
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    break
                
                elif key == ord(' '):  # Espacio - Confirmar palabra
                    if current_prediction and current_confidence > self.min_confidence:
                        self.translated_text.append(current_prediction)
                        print(f"✅ Agregado: {current_prediction} ({current_confidence:.1%})")
                        print(f"📝 Traducción: {' '.join(self.translated_text)}")
                        
                        # Hablar
                        self.speak_text(current_prediction)
                        
                        # Reset buffers
                        self.frame_buffer.clear()
                        self.prediction_buffer.clear()
                        current_prediction = None
                
                elif key == ord('c'):  # Limpiar
                    self.translated_text.clear()
                    self.frame_buffer.clear()
                    self.prediction_buffer.clear()
                    current_prediction = None
                    print("🗑️  Traducción limpiada")
        
        except KeyboardInterrupt:
            print("\n\n⚠️  Interrumpido por el usuario")
        
        finally:
            # Cleanup
            cap.release()
            cv2.destroyAllWindows()
            self.hands.close()
            self.pose.close()
            
            # Resumen final
            if self.translated_text:
                print("\n" + "="*60)
                print("📝 TRADUCCIÓN FINAL:")
                print("="*60)
                print(" ".join(self.translated_text))
                print("="*60)
            
            print("\n👋 ¡Hasta luego!")


# Ejecutar
if __name__ == "__main__":
    print("="*60)
    print("🤟 LSA TRADUCTOR EN TIEMPO REAL")
    print("="*60)
    print()
    
    # Verificar archivos necesarios
    required_files = [
        'models/lsa_model.h5',
        'models/label_encoder.pkl',
        'models/normalization_stats.json'
    ]
    
    missing_files = [f for f in required_files if not os.path.exists(f)]
    
    if missing_files:
        print("❌ Error: Archivos faltantes:")
        for f in missing_files:
            print(f"  - {f}")
        print("\n📝 Asegúrate de haber completado los pasos anteriores:")
        print("  1. python capture_training_videos.py")
        print("  2. python process_videos.py")
        print("  3. python dataset_builder.py")
        print("  4. python model_trainer.py")
        print("\nLuego ejecuta este script nuevamente.")
        exit(1)
    
    try:
        predictor = LSARealtimePredictor()
        predictor.run()
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrumpido por el usuario")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()