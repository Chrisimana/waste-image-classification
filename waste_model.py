"""Fungsi pendukung untuk proyek Waste Classification.

Dipakai bersama oleh notebook dan aplikasi Streamlit agar pra-pemrosesan gambar
dan perhitungan probabilitas identik saat pelatihan dan saat prediksi.
"""
import json
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from keras import layers
from PIL import Image, ImageOps

IMG_SIZE = 224
CLASS_NAMES = ['anorganik', 'organik']                        # indeks 0 dan 1
MODEL_DIR = Path(__file__).resolve().parent / 'models'


@keras.saving.register_keras_serializable(package='waste')
class ChannelAttention(layers.Layer):
    """Squeeze-and-Excitation: memberi bobot 0-1 pada tiap channel fitur.

    Input : [rata-rata per channel, maksimum per channel]
    Output: kedua ringkasan yang sudah dibobot. Hasilnya sama dengan membobot peta fitur lebih dulu
            lalu merangkumnya, tetapi jauh lebih hemat memori.
    """

    def __init__(self, reduction_ratio=16, **kwargs):
        super().__init__(**kwargs)
        self.reduction_ratio = reduction_ratio

    def build(self, input_shape):
        channels = input_shape[0][-1]
        self.fc1 = layers.Dense(max(1, channels // self.reduction_ratio), activation='relu', use_bias=False)
        self.fc2 = layers.Dense(channels, activation='sigmoid', use_bias=False)
        self.fc1.build((None, channels))
        self.fc2.build((None, max(1, channels // self.reduction_ratio)))
        super().build(input_shape)

    def call(self, inputs):
        avg, peak = inputs
        scale = self.fc2(self.fc1(avg))
        return [avg * scale, peak * scale]

    def compute_output_shape(self, input_shape):
        return [tuple(input_shape[0]), tuple(input_shape[1])]

    def get_config(self):
        return {**super().get_config(), 'reduction_ratio': self.reduction_ratio}


def to_array(img):
    """Gambar PIL -> array uint8 224x224x3. Nilai piksel TETAP 0-255, karena EfficientNetB0 menormalkannya sendiri."""
    img = ImageOps.exif_transpose(img).convert('RGB')         # foto ponsel sering tersimpan miring
    return np.asarray(img.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR), dtype='uint8')


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(np.asarray(z, dtype='float64'), -50, 50)))


def load_artifacts(model_dir=MODEL_DIR):
    model = keras.models.load_model(Path(model_dir) / 'waste_classifier.keras', compile=False)
    meta = json.loads((Path(model_dir) / 'meta.json').read_text(encoding='utf-8'))
    return model, meta


def predict_proba(model, images, temperature=1.0):
    """Probabilitas organik untuk daftar gambar PIL."""
    logits = [float(model(to_array(im)[None].astype('float32'), training=False)[0, 0]) for im in images]
    return sigmoid(np.array(logits) / temperature)


def grad_cam(model, img, class_idx):
    """Gambar dengan warna merah pada area yang mendorong model ke kelas class_idx."""
    feats = model.get_layer('backbone')(to_array(img)[None].astype('float32'), training=False)
    head = model.get_layer('head')
    with tf.GradientTape() as tape:
        tape.watch(feats)
        logit = head([tf.reduce_mean(feats, axis=(1, 2)), tf.reduce_max(feats, axis=(1, 2))], training=False)[0, 0]
        score = logit if class_idx == 1 else -logit
    weights = tf.reduce_mean(tape.gradient(score, feats), axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(weights * feats, axis=-1))[0].numpy()
    cam = cam / cam.max() if cam.max() > 0 else cam

    base = ImageOps.exif_transpose(img).convert('RGB')
    base.thumbnail((640, 640))
    heat = Image.fromarray((cam * 255).astype('uint8')).resize(base.size, Image.Resampling.BICUBIC)
    heat = np.asarray(heat, dtype='float32')[..., None] / 255 * 0.6
    out = np.asarray(base, dtype='float32') * (1 - heat) + np.array([255, 40, 0], dtype='float32') * heat
    return Image.fromarray(out.clip(0, 255).astype('uint8'))
