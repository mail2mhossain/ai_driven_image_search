
conda create --prefix D:\\conda_env\\ai_image_search Python=3.11 -y && conda activate D:\conda_env\ai_image_search 



### Install requirements:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

pip install git+https://github.com/huggingface/transformers


pip install git+https://github.com/huggingface/accelerate


pip install -r requirements.txt
```

### To remove the environment when done:
```bash
conda remove --name ai_image_search --all
```

### Run the App:
```bash
streamlit run web_app.py
```