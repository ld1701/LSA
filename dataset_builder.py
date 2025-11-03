"""
LSA Dataset Builder
Construye dataset de entrenamiento desde landmarks extraídos
"""

import numpy as np
import json
from pathlib import Path
from sklearn.model_selection import train_test_split
from collections import Counter

class LSADatasetBuilder:
    def __init__(self, landmarks_dir, sequence_length=30):
        """
        Args:
            landmarks_dir: directorio con landmarks organizados por seña
            sequence_length: número de frames por secuencia
        """
        self.landmarks_dir = Path(landmarks_dir)
        self.sequence_length = sequence_length
        self.feature_size = None
        
    def load_all_landmarks(self):
        """
        Carga todos los landmarks y retorna X, y
        """
        X = []
        y = []
        
        print("📁 Cargando landmarks...")
        
        # Recorrer cada directorio de seña
        for sign_dir in sorted(self.landmarks_dir.iterdir()):
            if not sign_dir.is_dir():
                continue
            
            sign_name = sign_dir.name
            landmark_files = list(sign_dir.glob('*_landmarks.json'))
            
            print(f"  ├─ {sign_name}: {len(landmark_files)} muestras")
            
            for landmark_file in landmark_files:
                try:
                    # Cargar landmarks
                    with open(landmark_file, 'r') as f:
                        frames_data = json.load(f)
                    
                    # Crear secuencia
                    sequence = self.create_sequence(frames_data)
                    
                    if sequence is not None:
                        X.append(sequence)
                        y.append(sign_name)
                
                except Exception as e:
                    print(f"    ⚠️  Error en {landmark_file.name}: {e}")
        
        print(f"\n✅ Total de muestras: {len(X)}")
        print(f"📊 Distribución de señas:")
        for sign, count in Counter(y).items():
            print(f"    {sign}: {count}")
        
        return np.array(X), np.array(y)
    
    def create_sequence(self, frames_data):
        """
        Convierte frames con landmarks a secuencia de longitud fija
        """
        if len(frames_data) < 5:  # Muy pocos frames
            return None
        
        # Sampling o padding para tener sequence_length frames
        if len(frames_data) >= self.sequence_length:
            # Hacer sampling uniforme
            indices = np.linspace(0, len(frames_data) - 1, self.sequence_length, dtype=int)
            sampled_frames = [frames_data[i] for i in indices]
        else:
            # Hacer padding repitiendo el último frame
            sampled_frames = frames_data.copy()
            while len(sampled_frames) < self.sequence_length:
                sampled_frames.append(frames_data[-1])
        
        # Convertir a array
        sequence = []
        for frame in sampled_frames:
            frame_vector = self.flatten_landmarks(frame['landmarks'])
            if frame_vector is None:
                return None
            sequence.append(frame_vector)
        
        sequence_array = np.array(sequence)
        
        # Guardar tamaño de features
        if self.feature_size is None:
            self.feature_size = sequence_array.shape[1]
        
        return sequence_array
    
    def flatten_landmarks(self, landmarks):
        """
        Convierte landmarks a vector plano
        Formato: [mano1 (63), mano2 (63), pose (36)]
        Total: 162 features
        """
        vector = []
        
        # Procesar manos (máximo 2 manos)
        hands = landmarks.get('hands', [])
        
        for i in range(2):  # Siempre 2 slots para manos
            if i < len(hands):
                vector.extend(hands[i])  # 21 landmarks × 3 coords = 63 valores
            else:
                vector.extend([0.0] * 63)  # Padding
        
        # Procesar pose
        pose = landmarks.get('pose', None)
        if pose:
            vector.extend(pose)  # 9 landmarks × 4 valores = 36 valores
        else:
            vector.extend([0.0] * 36)  # Padding
        
        # Verificar tamaño
        expected_size = 63 * 2 + 36  # 162
        if len(vector) != expected_size:
            return None
        
        return vector
    
    def split_dataset(self, X, y, test_size=0.2, val_size=0.1, random_state=42):
        """
        Divide en train, validation y test
        """
        print(f"\n📊 Dividiendo dataset...")
        print(f"  Test: {test_size*100}%")
        print(f"  Validation: {val_size*100}%")
        print(f"  Train: {(1-test_size-val_size)*100}%")
        
        # Separar test primero
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=random_state,
            stratify=y
        )
        
        # Separar train y validation
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=val_size_adjusted,
            random_state=random_state,
            stratify=y_temp
        )
        
        print(f"\n✅ División completada:")
        print(f"  Train: {len(X_train)} muestras")
        print(f"  Validation: {len(X_val)} muestras")
        print(f"  Test: {len(X_test)} muestras")
        
        return (X_train, y_train), (X_val, y_val), (X_test, y_test)
    
    def normalize_dataset(self, X_train, X_val, X_test):
        """
        Normaliza los datos usando estadísticas del train set
        """
        print("\n🔧 Normalizando datos...")
        
        # Calcular media y std del train set
        train_mean = np.mean(X_train, axis=(0, 1))
        train_std = np.std(X_train, axis=(0, 1)) + 1e-8  # Evitar división por 0
        
        # Normalizar
        X_train_norm = (X_train - train_mean) / train_std
        X_val_norm = (X_val - train_mean) / train_std
        X_test_norm = (X_test - train_mean) / train_std
        
        # Guardar estadísticas para uso posterior
        stats = {
            'mean': train_mean.tolist(),
            'std': train_std.tolist()
        }
        
        with open('models/normalization_stats.json', 'w') as f:
            json.dump(stats, f)
        
        print("✅ Normalización completada")
        
        return X_train_norm, X_val_norm, X_test_norm, stats
    
    def augment_sequence(self, sequence, noise_factor=0.01, speed_factor=0.1):
        """
        Aumentación de datos
        """
        augmented = sequence.copy()
        
        # Añadir ruido gaussiano
        noise = np.random.normal(0, noise_factor, sequence.shape)
        augmented += noise
        
        # Variación de velocidad (temporal stretching)
        if np.random.random() > 0.5:
            speed = 1 + np.random.uniform(-speed_factor, speed_factor)
            new_length = int(len(sequence) * speed)
            if new_length > 5:
                indices = np.linspace(0, len(sequence) - 1, new_length, dtype=int)
                augmented = augmented[indices]
                
                # Volver al tamaño original
                if len(augmented) != self.sequence_length:
                    indices = np.linspace(0, len(augmented) - 1, self.sequence_length, dtype=int)
                    augmented = augmented[indices]
        
        return augmented
    
    def build_complete_dataset(self, augment=True):
        """
        Construye el dataset completo listo para entrenar
        """
        print("🏗️  Construyendo dataset LSA\n")
        
        # Cargar datos
        X, y = self.load_all_landmarks()
        
        if len(X) == 0:
            raise ValueError("No se encontraron datos!")
        
        # Aumentación de datos si se requiere
        if augment and len(X) < 100:  # Solo si hay pocas muestras
            print(f"\n🔄 Aplicando aumentación de datos...")
            X_aug = []
            y_aug = []
            
            for seq, label in zip(X, y):
                X_aug.append(seq)
                y_aug.append(label)
                
                # Crear 2 versiones aumentadas de cada muestra
                for _ in range(2):
                    X_aug.append(self.augment_sequence(seq))
                    y_aug.append(label)
            
            X = np.array(X_aug)
            y = np.array(y_aug)
            print(f"✅ Dataset aumentado a {len(X)} muestras")
        
        # Dividir dataset
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = self.split_dataset(X, y)
        
        # Normalizar
        X_train, X_val, X_test, stats = self.normalize_dataset(X_train, X_val, X_test)
        
        print(f"\n📐 Forma de los datos:")
        print(f"  X_train: {X_train.shape}")
        print(f"  Features por frame: {self.feature_size}")
        
        return (X_train, y_train), (X_val, y_val), (X_test, y_test), stats


# Uso
if __name__ == "__main__":
    import os
    
    print("="*60)
    print("🏗️  LSA DATASET BUILDER")
    print("="*60)
    print()
    
    # Verificar que existe la carpeta landmarks
    if not os.path.exists('landmarks'):
        print("❌ ERROR: La carpeta 'landmarks' no existe")
        print("\n📝 Debes ejecutar primero:")
        print("  1. py capture_training_videos.py")
        print("  2. py process_videos.py")
        print("  3. py dataset_builder.py  ← (estás aquí)")
        exit(1)
    
    # Verificar que haya archivos en landmarks
    landmark_files = []
    for root, dirs, files in os.walk('landmarks'):
        landmark_files.extend([f for f in files if f.endswith('.json') and 'landmarks' in f])
    
    if len(landmark_files) == 0:
        print("❌ ERROR: La carpeta 'landmarks' está vacía")
        print("\n📝 Debes ejecutar primero:")
        print("  1. py capture_training_videos.py  ← Captura videos")
        print("  2. py process_videos.py           ← Extrae landmarks")
        print("  3. py dataset_builder.py          ← (estás aquí)")
        print(f"\n📂 Carpeta landmarks existe pero está vacía")
        exit(1)
    
    print(f"✅ Encontrados {len(landmark_files)} archivos de landmarks")
    
    os.makedirs('models', exist_ok=True)
    
    # Construir dataset
    builder = LSADatasetBuilder(landmarks_dir='landmarks', sequence_length=30)
    
    try:
        (X_train, y_train), (X_val, y_val), (X_test, y_test), stats = builder.build_complete_dataset(augment=True)
        
        # Guardar dataset procesado
        np.save('models/X_train.npy', X_train)
        np.save('models/y_train.npy', y_train)
        np.save('models/X_val.npy', X_val)
        np.save('models/y_val.npy', y_val)
        np.save('models/X_test.npy', X_test)
        np.save('models/y_test.npy', y_test)
        
        print("\n💾 Dataset guardado en models/")
        print("\n✅ ¡Listo para entrenar!")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")