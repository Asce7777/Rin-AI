# setup_models.py
import openwakeword

def main():
    openwakeword.utils.download_models()
    print("openWakeWord models downloaded.")

if __name__ == "__main__":
    main()
