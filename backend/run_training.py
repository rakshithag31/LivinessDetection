import sys
import os

# Add the backend directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from train_model import main

if __name__ == "__main__":
    print("="*60)
    print("FACE LIVENESS MODEL TRAINING")
    print("="*60)
    print("This script will train a model using 100 images from the dataset")
    print("and generate a large pickle file for the face liveness detection system.")
    print("="*60)
    
    try:
        result = main()
        if result == 0:
            print("\n🎉 Training completed successfully!")
            print("You can now run the main.py server and check the model status.")
        else:
            print("\n❌ Training failed!")
            sys.exit(1)
    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Training failed with error: {str(e)}")
        sys.exit(1)
