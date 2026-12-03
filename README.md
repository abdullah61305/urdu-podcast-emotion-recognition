# Urdu podcast emotions

Streamlit app for our deep learning course project. Upload one episode CSV (`start_s`, `transcript`) and it predicts an emotion for every clip, shows the trend in 5 minute bins and a per-clip timeline.

Model: `intfloat/multilingual-e5-base` (mean pooling) + a small MLP trained with focal loss and a class-balanced sampler on the human labels (12 emotions). The repo only has code and the trained weights, no data.

Run locally:

```
pip install -r requirements.txt
streamlit run app.py
```
