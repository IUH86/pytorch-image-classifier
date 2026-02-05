# PyTorch Image Classifier
This is a simple machine learning system that classifies images using a CNN and a Streamlit web interface.

## Setup Instructions
1. **Clone the repository**: `git clone <your-repo-url>`
2. **Create a virtual environment**: `python -m venv .venv`
3. **Activate the environment**: 
   - Windows: `.venv\Scripts\activate`
   - Mac/Linux: `source .venv/bin/activate`
4. **Install dependencies**: `pip install -r requirements.txt`

## How to Run
1. **Train the model**: Run `python train.py` to generate `model_weights.pth`.
2. **Launch the web app**: Run `streamlit run app.py` to start the interface.

## Project Structure
- `model.py`: CNN architecture.
- `train.py`: Training script for CIFAR-10.
- `app.py`: Streamlit web interface.
- `test_images/`: Folder containing images for testing.