#!/usr/bin/env python3
"""
Setup script for Clinical TLF RAG Experiments
Initializes the environment and validates the installation
"""

import os
import sys
import json
import subprocess
from pathlib import Path

def check_python_version():
    """Check if Python version is compatible"""
    
    print("🐍 Checking Python version...")
    
    if sys.version_info < (3, 8):
        print("❌ Python 3.8+ is required")
        print(f"   Current version: {sys.version}")
        return False
    
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
    return True

def install_requirements():
    """Install required packages"""
    
    print("\n📦 Installing requirements...")
    
    requirements_file = Path(__file__).parent.parent / "requirements/requirements.txt"
    
    if not requirements_file.exists():
        print("❌ Requirements file not found")
        return False
    
    try:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-r", str(requirements_file)
        ])
        print("✅ Requirements installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install requirements: {e}")
        return False

def create_config():
    """Create configuration file from template"""
    
    print("\n⚙️ Setting up configuration...")
    
    config_dir = Path(__file__).parent.parent / "config"
    template_file = config_dir / "config_template.json"
    config_file = config_dir / "config.json"
    
    if config_file.exists():
        print("✅ Configuration file already exists")
        return True
    
    if not template_file.exists():
        print("❌ Configuration template not found")
        return False
    
    try:
        # Copy template to config
        with open(template_file, 'r') as f:
            config = json.load(f)
        
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)
        
        print("✅ Configuration file created")
        print(f"   Please edit {config_file} with your API keys")
        return True
    except Exception as e:
        print(f"❌ Failed to create configuration: {e}")
        return False

def validate_directory_structure():
    """Validate that all required directories exist"""
    
    print("\n📁 Validating directory structure...")
    
    base_dir = Path(__file__).parent.parent
    
    required_dirs = [
        "src",
        "src/llm_clients",
        "src/rag_methods", 
        "src/evaluation",
        "src/experiment_framework",
        "data",
        "data/templates",
        "data/queries",
        "data/sample_results",
        "analysis",
        "analysis/statistical_analysis",
        "analysis/figure_generation",
        "analysis/table_generation",
        "config",
        "scripts",
        "tests",
        "docs",
        "requirements"
    ]
    
    missing_dirs = []
    
    for dir_path in required_dirs:
        full_path = base_dir / dir_path
        if not full_path.exists():
            missing_dirs.append(dir_path)
        else:
            print(f"✅ {dir_path}")
    
    if missing_dirs:
        print(f"\n❌ Missing directories:")
        for dir_path in missing_dirs:
            print(f"   - {dir_path}")
        return False
    
    print("✅ All required directories present")
    return True

def validate_sample_data():
    """Validate that sample data files exist"""
    
    print("\n📄 Validating sample data...")
    
    base_dir = Path(__file__).parent.parent
    
    required_files = [
        "data/templates/sample_template.json",
        "data/queries/sample_query.json",
        "data/sample_results/sample_experiment_result.json"
    ]
    
    missing_files = []
    
    for file_path in required_files:
        full_path = base_dir / file_path
        if not full_path.exists():
            missing_files.append(file_path)
        else:
            print(f"✅ {file_path}")
    
    if missing_files:
        print(f"\n❌ Missing sample data files:")
        for file_path in missing_files:
            print(f"   - {file_path}")
        return False
    
    print("✅ All sample data files present")
    return True

def test_imports():
    """Test that key packages can be imported"""
    
    print("\n🧪 Testing package imports...")
    
    test_packages = [
        "pandas",
        "numpy", 
        "matplotlib",
        "seaborn",
        "scipy",
        "sklearn"
    ]
    
    failed_imports = []
    
    for package in test_packages:
        try:
            __import__(package)
            print(f"✅ {package}")
        except ImportError:
            failed_imports.append(package)
            print(f"❌ {package}")
    
    if failed_imports:
        print(f"\n❌ Failed to import: {', '.join(failed_imports)}")
        print("   Please install missing packages")
        return False
    
    print("✅ All required packages available")
    return True

def run_sample_test():
    """Run a quick sample test"""
    
    print("\n🧪 Running sample test...")
    
    try:
        # Import sample experiment script
        sys.path.append(str(Path(__file__).parent))
        
        # Just test that the script can be imported
        import run_sample_experiment
        
        print("✅ Sample experiment script loads successfully")
        return True
    except Exception as e:
        print(f"❌ Sample test failed: {e}")
        return False

def main():
    """Main setup function"""
    
    print("🚀 CLINICAL TLF RAG EXPERIMENTS - SETUP")
    print("=" * 50)
    
    checks = [
        ("Python Version", check_python_version),
        ("Directory Structure", validate_directory_structure),
        ("Sample Data", validate_sample_data),
        ("Requirements Installation", install_requirements),
        ("Package Imports", test_imports),
        ("Configuration Setup", create_config),
        ("Sample Test", run_sample_test)
    ]
    
    passed = 0
    total = len(checks)
    
    for check_name, check_func in checks:
        print(f"\n{'='*20} {check_name} {'='*20}")
        if check_func():
            passed += 1
        else:
            print(f"❌ {check_name} failed")
    
    print(f"\n{'='*50}")
    print(f"📊 SETUP SUMMARY: {passed}/{total} checks passed")
    
    if passed == total:
        print("🎉 SETUP COMPLETED SUCCESSFULLY!")
        print("\nNext steps:")
        print("1. Edit config/config.json with your API keys")
        print("2. Run: python scripts/run_sample_experiment.py")
        print("3. Add your own templates and queries")
        print("4. Run full experiments")
        return 0
    else:
        print("⚠️ Setup incomplete - please fix the failed checks above")
        return 1

if __name__ == "__main__":
    exit(main())
