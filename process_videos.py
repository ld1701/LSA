"""
Procesador de Videos LSA
Extrae landmarks de todos los videos de entrenamiento
"""

import cv2
import mediapipe as mp
import numpy as np
import json
import os
from pathlib import Path
from tqdm import tqdm

class LSAVideoProcessor:
    def __init__(self):
        print("🚀 Inicializando MediaPipe...")
        
        self.mp_hands = mp.solutions.hands
        self.mp_pose = mp.solutions.pose
        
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
        
        print("✅ MediaPipe listo\n")
    
    def extract_from_video(self, video_path):
        """
        Extrae landmarks de un video completo
        """
        cap = cv2.VideoCapture(video_path)
        frames_data = []
        frame_count = 0
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convertir BGR a RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Procesar frame
            landmarks = self.extract_from_frame(frame_rgb)
            
            if landmarks:
                frames_data.append({
                    'frame_number': frame_count,
                    'landmarks': landmarks
                })
            
            frame_count += 1
        
        cap.release()
        
        return frames_data
    
    def extract_from_frame(self, frame_rgb):
        """
        Extrae landmarks de un solo frame
        """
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
        
        # Detectar pose (parte superior del cuerpo)
        pose_results = self.pose.process(frame_rgb)
        if pose_results.pose_landmarks:
            pose_points = []
            # Landmarks relevantes: cabeza, hombros, codos, muñecas, caderas
            relevant_indices = [0, 11, 12, 13, 14, 15, 16, 23, 24]
            for idx in relevant_indices:
                landmark = pose_results.pose_landmarks.landmark[idx]
                pose_points.extend([landmark.x, landmark.y, landmark.z, landmark.visibility])
            landmarks_data['pose'] = pose_points
        
        # Solo retornar si detectamos al menos una mano
        if landmarks_data['hands']:
            return landmarks_data
        return None
    
    def process_all_videos(self, input_dir='training_videos', output_dir='landmarks'):
        """
        Procesa todos los videos y extrae landmarks
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        if not input_path.exists():
            print(f"❌ Error: Directorio '{input_dir}' no existe")
            print("Primero ejecuta capture_training_videos.py")
            return
        
        print("="*60)
        print("🎬 PROCESADOR DE VIDEOS LSA")
        print("="*60)
        print(f"\nDirectorio de entrada: {input_dir}")
        print(f"Directorio de salida: {output_dir}\n")
        
        # Contar videos totales
        total_videos = 0
        sign_dirs = []
        for sign_dir in sorted(input_path.iterdir()):
            if sign_dir.is_dir():
                video_count = len(list(sign_dir.glob('*.mp4')))
                if video_count > 0:
                    sign_dirs.append(sign_dir)
                    total_videos += video_count
        
        if total_videos == 0:
            print("❌ No se encontraron videos para procesar")
            return
        
        print(f"📹 Videos encontrados: {total_videos}")
        print(f"🏷️  Señas encontradas: {len(sign_dirs)}\n")
        
        # Estadísticas
        stats = {
            'total_videos': total_videos,
            'processed_videos': 0,
            'failed_videos': 0,
            'signs': {}
        }
        
        # Procesar cada seña
        with tqdm(total=total_videos, desc="Procesando videos") as pbar:
            for sign_dir in sign_dirs:
                sign_name = sign_dir.name
                
                # Crear directorio de salida para esta seña
                sign_output_dir = output_path / sign_name
                sign_output_dir.mkdir(exist_ok=True)
                
                video_files = list(sign_dir.glob('*.mp4'))
                
                stats['signs'][sign_name] = {
                    'total': len(video_files),
                    'processed': 0,
                    'failed': 0,
                    'avg_frames': 0
                }
                
                frames_counts = []
                
                for video_file in video_files:
                    try:
                        # Extraer landmarks
                        landmarks_data = self.extract_from_video(str(video_file))
                        
                        if len(landmarks_data) < 5:
                            stats['failed_videos'] += 1
                            stats['signs'][sign_name]['failed'] += 1
                            pbar.set_postfix_str(f"⚠️ {video_file.name}: Muy pocos frames")
                        else:
                            # Guardar landmarks
                            output_file = sign_output_dir / f"{video_file.stem}_landmarks.json"
                            with open(output_file, 'w') as f:
                                json.dump(landmarks_data, f)
                            
                            stats['processed_videos'] += 1
                            stats['signs'][sign_name]['processed'] += 1
                            frames_counts.append(len(landmarks_data))
                    
                    except Exception as e:
                        stats['failed_videos'] += 1
                        stats['signs'][sign_name]['failed'] += 1
                        pbar.set_postfix_str(f"❌ Error: {video_file.name}")
                    
                    pbar.update(1)
                
                # Calcular promedio de frames
                if frames_counts:
                    stats['signs'][sign_name]['avg_frames'] = int(np.mean(frames_counts))
        
        # Mostrar resumen
        self.print_summary(stats)
        
        # Guardar estadísticas
        stats_file = output_path / 'processing_stats.json'
        with open(stats_file, 'w') as f:
            json.dump(stats, f, indent=2)
        
        print(f"\n💾 Estadísticas guardadas en: {stats_file}")
    
    def print_summary(self, stats):
        """
        Imprime resumen del procesamiento
        """
        print("\n" + "="*60)
        print("📊 RESUMEN DEL PROCESAMIENTO")
        print("="*60)
        
        print(f"\n✅ Videos procesados: {stats['processed_videos']}/{stats['total_videos']}")
        print(f"❌ Videos fallidos: {stats['failed_videos']}/{stats['total_videos']}")
        
        success_rate = (stats['processed_videos'] / stats['total_videos'] * 100) if stats['total_videos'] > 0 else 0
        print(f"📈 Tasa de éxito: {success_rate:.1f}%")
        
        print("\n📋 Detalle por seña:")
        print("-" * 60)
        
        for sign_name, sign_stats in sorted(stats['signs'].items()):
            status = "✅" if sign_stats['failed'] == 0 else "⚠️"
            print(f"{status} {sign_name:15} | "
                  f"Procesados: {sign_stats['processed']:2}/{sign_stats['total']:2} | "
                  f"Avg frames: {sign_stats['avg_frames']:3}")
        
        print("="*60)
        
        if stats['failed_videos'] > 0:
            print("\n⚠️  Algunos videos fallaron. Posibles causas:")
            print("  - Manos no detectadas en el video")
            print("  - Iluminación muy baja")
            print("  - Video muy corto")
            print("  - Seña fuera de cuadro")
            print("\n💡 Considera re-grabar los videos fallidos")
        
        print("\n✅ ¡Procesamiento completado!")
        print(f"\n📝 Próximo paso: Construir dataset con dataset_builder.py")
    
    def visualize_landmarks(self, video_path, output_path=None):
        """
        Visualiza landmarks sobre un video (útil para debugging)
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"❌ Error: No se pudo abrir {video_path}")
            return
        
        mp_drawing = mp.solutions.drawing_utils
        
        # Configurar video de salida si se especifica
        if output_path:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        print(f"🎥 Visualizando: {video_path}")
        print("Presiona Q para salir")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Procesar
            hands_results = self.hands.process(frame_rgb)
            pose_results = self.pose.process(frame_rgb)
            
            # Dibujar landmarks
            if hands_results.multi_hand_landmarks:
                for hand_landmarks in hands_results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, 
                        hand_landmarks, 
                        self.mp_hands.HAND_CONNECTIONS,
                        mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                        mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2)
                    )
            
            if pose_results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    pose_results.pose_landmarks,
                    self.mp_pose.POSE_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2, circle_radius=2),
                    mp_drawing.DrawingSpec(color=(255, 255, 0), thickness=2)
                )
            
            # Mostrar
            cv2.imshow('Landmarks Visualization', frame)
            
            # Guardar si se especificó
            if output_path:
                out.write(frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        if output_path:
            out.close()
            print(f"💾 Video guardado en: {output_path}")
        cv2.destroyAllWindows()
    
    def close(self):
        """
        Libera recursos
        """
        self.hands.close()
        self.pose.close()


# Ejecutar
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Procesar videos LSA y extraer landmarks')
    parser.add_argument('--input', default='training_videos', help='Directorio de videos de entrada')
    parser.add_argument('--output', default='landmarks', help='Directorio de salida para landmarks')
    parser.add_argument('--visualize', help='Visualizar landmarks de un video específico')
    parser.add_argument('--save-viz', help='Guardar video con landmarks visualizados')
    
    args = parser.parse_args()
    
    processor = LSAVideoProcessor()
    
    try:
        if args.visualize:
            # Modo visualización
            processor.visualize_landmarks(args.visualize, args.save_viz)
        else:
            # Modo procesamiento normal
            processor.process_all_videos(args.input, args.output)
    
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrumpido por el usuario")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        processor.close()
    
    print("\n👋 ¡Proceso finalizado!")