"""
Script para crear la estructura inicial del proyecto LSA
"""

import os
from pathlib import Path

def create_project_structure():
    """
    Crea la estructura de carpetas del proyecto
    """
    
    print("🏗️  Creando estructura del proyecto LSA Translator...\n")
    
    # Directorios principales
    directories = [
        'training_videos',
        'landmarks', 
        'models',
        'notebooks',
        'utils',
    ]
    
    # Crear directorios
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        print(f"✅ Creado: {directory}/")
    
    # Crear __init__.py en utils
    (Path('utils') / '__init__.py').touch()
    
    # Crear .gitignore
    gitignore_content = """# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
venv/
env/
ENV/

# Jupyter
.ipynb_checkpoints/
*.ipynb

# Datos y modelos (muy pesados para git)
training_videos/
landmarks/
models/*.h5
models/*.npy
models/*.pkl

# Mantener estructura pero no contenido
!training_videos/.gitkeep
!landmarks/.gitkeep
!models/.gitkeep

# IDEs
.vscode/
.idea/
*.swp
*.swo

# OS
.DS_Store
Thumbs.db

# Logs
*.log
"""
    
    with open('.gitignore', 'w') as f:
        f.write(gitignore_content)
    print("✅ Creado: .gitignore")
    
    # Crear archivos .gitkeep para mantener carpetas vacías en git
    for directory in ['training_videos', 'landmarks', 'models']:
        (Path(directory) / '.gitkeep').touch()
    
    print("\n" + "="*60)
    print("✅ ESTRUCTURA CREADA EXITOSAMENTE")
    print("="*60)
    
    print("\n📁 Estructura del proyecto:")
    print("""
lsa-translator/
├── training_videos/     # Videos de entrenamiento
├── landmarks/           # Landmarks extraídos
├── models/              # Modelos entrenados
├── notebooks/           # Jupyter notebooks (opcional)
├── utils/               # Utilidades (opcional)
├── .gitignore
├── requirements.txt
└── scripts principales...
    """)
    
    print("\n📝 Próximos pasos:")
    print("1. Activar entorno virtual:")
    print("   source venv/bin/activate  (Linux/Mac)")
    print("   venv\\Scripts\\activate  (Windows)")
    print("\n2. Instalar dependencias:")
    print("   pip install -r requirements.txt")
    print("\n3. Empezar a capturar videos:")
    print("   python capture_training_videos.py")
    

if __name__ == "__main__":
    create_project_structure()