"""
LSA Model Trainer
Entrena modelo LSTM para reconocimiento de señas LSA
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.preprocessing import LabelEncoder
import pickle
import json
from datetime import datetime
import matplotlib.pyplot as plt

class LSAModelTrainer:
    def __init__(self, sequence_length, num_features):
        self.sequence_length = sequence_length
        self.num_features = num_features
        self.model = None
        self.label_encoder = LabelEncoder()
        self.history = None
        
    def build_lstm_model(self, num_classes):
        """
        Modelo LSTM para clasificación de señas
        """
        print("🏗️  Construyendo modelo LSTM...")
        
        model = keras.Sequential([
            # Input
            layers.Input(shape=(self.sequence_length, self.num_features)),
            
            # LSTM layers con regularización
            layers.LSTM(128, return_sequences=True, dropout=0.2, recurrent_dropout=0.2),
            layers.BatchNormalization(),
            
            layers.LSTM(64, return_sequences=True, dropout=0.2, recurrent_dropout=0.2),
            layers.BatchNormalization(),
            
            layers.LSTM(32, dropout=0.2, recurrent_dropout=0.2),
            layers.BatchNormalization(),
            
            # Dense layers
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.4),
            
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.3),
            
            # Output
            layers.Dense(num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        
        print("\n📊 Arquitectura del modelo:")
        model.summary()
        
        return model
    
    def build_lightweight_model(self, num_classes):
        """
        Modelo más ligero para predicción rápida
        """
        print("🏗️  Construyendo modelo ligero...")
        
        model = keras.Sequential([
            layers.Input(shape=(self.sequence_length, self.num_features)),
            
            layers.LSTM(64, return_sequences=True),
            layers.Dropout(0.3),
            
            layers.LSTM(32),
            layers.Dropout(0.3),
            
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.2),
            
            layers.Dense(num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def prepare_labels(self, y_train, y_val, y_test):
        """
        Codifica labels a números
        """
        print("\n🏷️  Codificando labels...")
        
        y_train_encoded = self.label_encoder.fit_transform(y_train)
        y_val_encoded = self.label_encoder.transform(y_val)
        y_test_encoded = self.label_encoder.transform(y_test)
        
        print(f"  Clases encontradas: {len(self.label_encoder.classes_)}")
        print(f"  Labels: {list(self.label_encoder.classes_)}")
        
        return y_train_encoded, y_val_encoded, y_test_encoded
    
    def train(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=32):
        """
        Entrena el modelo
        """
        print("\n🚀 Iniciando entrenamiento...")
        print(f"  Epochs: {epochs}")
        print(f"  Batch size: {batch_size}")
        print(f"  Muestras de entrenamiento: {len(X_train)}")
        print(f"  Muestras de validación: {len(X_val)}")
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=7,
                min_lr=1e-6,
                verbose=1
            ),
            keras.callbacks.ModelCheckpoint(
                'models/best_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        # Entrenar
        print("\n⏳ Entrenando...\n")
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        print("\n✅ Entrenamiento completado!")
        
        return self.history
    
    def evaluate(self, X_test, y_test):
        """
        Evalúa el modelo en el test set
        """
        print("\n📊 Evaluando modelo en test set...")
        
        loss, accuracy = self.model.evaluate(X_test, y_test, verbose=0)
        
        print(f"\n  Test Loss: {loss:.4f}")
        print(f"  Test Accuracy: {accuracy*100:.2f}%")
        
        # Predicciones detalladas
        y_pred_probs = self.model.predict(X_test)
        y_pred = np.argmax(y_pred_probs, axis=1)
        
        # Matriz de confusión
        from sklearn.metrics import classification_report, confusion_matrix
        
        print("\n📈 Reporte de clasificación:")
        print(classification_report(
            y_test, 
            y_pred, 
            target_names=self.label_encoder.classes_
        ))
        
        # Guardar matriz de confusión
        cm = confusion_matrix(y_test, y_pred)
        self.plot_confusion_matrix(cm, self.label_encoder.classes_)
        
        return loss, accuracy
    
    def plot_confusion_matrix(self, cm, class_names):
        """
        Visualiza matriz de confusión
        """
        plt.figure(figsize=(10, 8))
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title('Matriz de Confusión')
        plt.colorbar()
        
        tick_marks = np.arange(len(class_names))
        plt.xticks(tick_marks, class_names, rotation=45)
        plt.yticks(tick_marks, class_names)
        
        # Añadir valores
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, format(cm[i, j], 'd'),
                        ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black")
        
        plt.ylabel('Etiqueta Real')
        plt.xlabel('Etiqueta Predicha')
        plt.tight_layout()
        plt.savefig('models/confusion_matrix.png')
        print("  📊 Matriz de confusión guardada en models/confusion_matrix.png")
    
    def plot_training_history(self):
        """
        Visualiza el proceso de entrenamiento
        """
        if self.history is None:
            print("⚠️  No hay historial de entrenamiento")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Accuracy
        ax1.plot(self.history.history['accuracy'], label='Train')
        ax1.plot(self.history.history['val_accuracy'], label='Validation')
        ax1.set_title('Accuracy durante el entrenamiento')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)
        
        # Loss
        ax2.plot(self.history.history['loss'], label='Train')
        ax2.plot(self.history.history['val_loss'], label='Validation')
        ax2.set_title('Loss durante el entrenamiento')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig('models/training_history.png')
        print("📈 Gráficas guardadas en models/training_history.png")
        plt.show()
    
    def save_model(self, model_dir='models'):
        """
        Guarda el modelo y metadatos
        """
        print("\n💾 Guardando modelo...")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Guardar modelo
        model_path = f"{model_dir}/lsa_model_{timestamp}.h5"
        self.model.save(model_path)
        print(f"  ✅ Modelo: {model_path}")
        
        # Guardar también como modelo activo
        self.model.save(f"{model_dir}/lsa_model.h5")
        
        # Guardar label encoder
        encoder_path = f"{model_dir}/label_encoder.pkl"
        with open(encoder_path, 'wb') as f:
            pickle.dump(self.label_encoder, f)
        print(f"  ✅ Encoder: {encoder_path}")
        
        # Guardar metadatos
        metadata = {
            'timestamp': timestamp,
            'num_classes': len(self.label_encoder.classes_),
            'classes': list(self.label_encoder.classes_),
            'sequence_length': self.sequence_length,
            'num_features': self.num_features,
            'model_architecture': 'LSTM',
        }
        
        if self.history:
            metadata['final_accuracy'] = float(self.history.history['accuracy'][-1])
            metadata['final_val_accuracy'] = float(self.history.history['val_accuracy'][-1])
        
        metadata_path = f"{model_dir}/model_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        print(f"  ✅ Metadata: {metadata_path}")
        
        print("\n✅ Modelo guardado exitosamente!")
    
    def load_model(self, model_path='models/lsa_model.h5', encoder_path='models/label_encoder.pkl'):
        """
        Carga un modelo guardado
        """
        print("📂 Cargando modelo...")
        
        self.model = keras.models.load_model(model_path)
        
        with open(encoder_path, 'rb') as f:
            self.label_encoder = pickle.load(f)
        
        print("✅ Modelo cargado!")
        return self.model


# Script de entrenamiento completo
if __name__ == "__main__":
    import os
    import sys
    
    print("="*60)
    print("🎓 LSA MODEL TRAINER")
    print("="*60)
    print()
    
    # Verificar que existan los datos
    required_files = [
        'models/X_train.npy',
        'models/y_train.npy',
        'models/X_val.npy',
        'models/y_val.npy',
        'models/X_test.npy',
        'models/y_test.npy'
    ]
    
    missing_files = [f for f in required_files if not os.path.exists(f)]
    
    if missing_files:
        print("❌ Error: Archivos faltantes del dataset:")
        for f in missing_files:
            print(f"  - {f}")
        print("\n📝 Debes ejecutar primero:")
        print("  1. py capture_training_videos.py  ✅ (ya hecho)")
        print("  2. py process_videos.py           ✅ (ya hecho)")
        print("  3. py dataset_builder.py          ← ¡Ejecuta esto!")
        print("  4. py model_trainer.py            ← (estás aquí)")
        sys.exit(1)
    
    # Cargar datos
    print("\n📂 Cargando datos preprocesados...")
    X_train = np.load('models/X_train.npy')
    y_train = np.load('models/y_train.npy')
    X_val = np.load('models/X_val.npy')
    y_val = np.load('models/y_val.npy')
    X_test = np.load('models/X_test.npy')
    y_test = np.load('models/y_test.npy')
    
    print(f"  Train: {X_train.shape}")
    print(f"  Val: {X_val.shape}")
    print(f"  Test: {X_test.shape}")
    
    # Crear trainer
    sequence_length = X_train.shape[1]
    num_features = X_train.shape[2]
    
    trainer = LSAModelTrainer(sequence_length, num_features)
    
    # Codificar labels
    y_train_enc, y_val_enc, y_test_enc = trainer.prepare_labels(y_train, y_val, y_test)
    num_classes = len(trainer.label_encoder.classes_)
    
    # Construir modelo
    print("\n" + "="*60)
    choice = input("¿Modelo ligero (L) o completo (C)? [L/C]: ").strip().upper()
    
    if choice == 'L':
        trainer.build_lightweight_model(num_classes)
    else:
        trainer.build_lstm_model(num_classes)
    
    # Entrenar
    print("\n" + "="*60)
    epochs = int(input("Número de epochs [100]: ") or "100")
    batch_size = int(input("Batch size [32]: ") or "32")
    
    trainer.train(
        X_train, y_train_enc,
        X_val, y_val_enc,
        epochs=epochs,
        batch_size=batch_size
    )
    
    # Evaluar
    trainer.evaluate(X_test, y_test_enc)
    
    # Visualizar
    trainer.plot_training_history()
    
    # Guardar
    trainer.save_model()
    
    print("\n" + "="*60)
    print("✅ ENTRENAMIENTO COMPLETADO")
    print("="*60)
    print("\nArchivos generados:")
    print("  - models/lsa_model.h5")
    print("  - models/label_encoder.pkl")
    print("  - models/model_metadata.json")
    print("  - models/training_history.png")
    print("  - models/confusion_matrix.png")
    print("\n🎥 Ahora puedes probar en tiempo real con real_time_predictor.py")