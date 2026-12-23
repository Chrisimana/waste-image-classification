"""Demo interaktif: klasifikasi sampah organik dan anorganik dari foto.

Jalankan secara lokal:  streamlit run app.py
(jalankan notebook terlebih dahulu agar folder models/ terisi)
"""
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from waste_model import grad_cam, load_artifacts, predict_proba

st.set_page_config(page_title='Waste Classifier', layout='wide')
SAMPLES = sorted((Path(__file__).resolve().parent / 'samples').glob('*.jpg'))
MAX_FILES = 50


@st.cache_resource(show_spinner='Memuat model...')
def load():
    return load_artifacts()


try:
    model, meta = load()
except (FileNotFoundError, ValueError) as e:
    st.error('Model belum dapat dimuat. Jalankan notebook, lalu salin isi folder models/ ke repositori ini.')
    st.caption(str(e))
    st.stop()
names = meta['class_names']                                   # indeks 0 = anorganik, 1 = organik


def judge(p, cut):
    """Kelas terpilih, probabilitasnya, dan apakah model cukup yakin."""
    idx = int(p >= 0.5)
    conf = p if idx == 1 else 1 - p
    return idx, conf, conf >= cut


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header('Tentang model')
    st.write(meta['model'])
    m = meta['metrics_test']
    st.caption(f"Dievaluasi pada {m['n_test']:,} gambar uji yang tidak dipakai saat pelatihan.")
    c1, c2 = st.columns(2)
    c1.metric('Akurasi', f"{m['accuracy']:.1%}")
    c2.metric('ROC-AUC', f"{m['roc_auc']:.3f}")
    c1.metric('Recall organik', f"{m['recall_organik']:.1%}")
    c2.metric('Recall anorganik', f"{m['recall_anorganik']:.1%}")
    st.divider()
    cut = st.slider('Ambang keyakinan', 0.50, 0.99, float(meta['min_confidence']), 0.01,
                    help='Di bawah ambang ini, model menjawab "ragu". Makin tinggi ambangnya, makin sedikit foto yang '
                         'dijawab, tetapi jawabannya cenderung lebih akurat.')
    st.caption(f"Pada ambang bawaan ({meta['min_confidence']:.2f}), model menjawab {m['answered']:.0%} gambar uji "
               f"dengan akurasi {m['accuracy_answered']:.1%}.")
    st.divider()
    st.caption('Data: Waste Classification Data (Sashaank Sekar, Kaggle, CC BY-SA 4.0). Kelas anorganik berarti sampah '
               'yang dapat didaur ulang. Model hanya mengenal dua kelas, sehingga foto yang bukan sampah pun tetap dinilai.')

# ----------------------------------------------------------------------------- header
st.title('Waste Classifier')
st.write('Unggah foto sampah, dan model akan menilai apakah sampah tersebut **organik** atau **anorganik**, '
         'atau mengatakan bahwa ia ragu.')
st.info('Gunakan foto **satu jenis sampah** yang terlihat jelas. Model tidak dapat mengenali foto yang bukan sampah '
        'dan akan tetap memilih salah satu kelas.')
tab1, tab2 = st.tabs(['Satu foto', 'Banyak foto'])

# ----------------------------------------------------------------------------- tab 1
with tab1:
    source = st.radio('Sumber foto', (['Foto contoh'] if SAMPLES else []) + ['Unggah foto', 'Kamera'], horizontal=True)
    if source == 'Foto contoh':
        picked = st.selectbox('Pilih contoh', SAMPLES, format_func=lambda p: p.stem.replace('_', ' '))
    elif source == 'Unggah foto':
        picked = st.file_uploader('Foto (JPG atau PNG)', type=['jpg', 'jpeg', 'png'])
    else:
        picked = st.camera_input('Ambil foto')

    if picked is None:
        st.info('Pilih foto untuk melihat hasilnya.')
    else:
        img = Image.open(picked)
        p = float(predict_proba(model, [img], meta['temperature'])[0])
        idx, conf, sure = judge(p, cut)
        left, mid, right = st.columns(3)
        with left:
            if sure:
                st.success(f'**{names[idx].capitalize()}**')
            else:
                st.warning(f'**Ragu**, cenderung {names[idx]}. Periksa sendiri atau foto ulang lebih dekat.')
            st.metric('Keyakinan', f'{conf:.1%}')
            st.bar_chart(pd.Series({names[0]: 1 - p, names[1]: p}, name='Probabilitas'), horizontal=True, height=170)
        mid.image(img, caption='Foto asli', width='stretch')
        right.image(grad_cam(model, img, idx), width='stretch', caption=f'Merah: area yang mendorong ke kelas {names[idx]}')

# ----------------------------------------------------------------------------- tab 2
with tab2:
    files = st.file_uploader(f'Beberapa foto sekaligus (maksimal {MAX_FILES})', type=['jpg', 'jpeg', 'png'],
                             accept_multiple_files=True)
    if files:
        if len(files) > MAX_FILES:
            st.warning(f'Hanya {MAX_FILES} foto pertama yang dinilai.')
        files = files[:MAX_FILES]
        with st.spinner('Menilai foto...'):
            probs = [float(predict_proba(model, [Image.open(f)], meta['temperature'])[0]) for f in files]
        res = [judge(p, cut) for p in probs]
        out = pd.DataFrame({'berkas': [f.name for f in files], 'hasil': [names[i] if s else 'ragu' for i, _, s in res],
                            'keyakinan': [round(c, 4) for _, c, _ in res], 'probabilitas_organik': [round(p, 4) for p in probs]})
        for col, k in zip(st.columns(3), [*names[::-1], 'ragu']):
            col.metric(k.capitalize(), int((out['hasil'] == k).sum()))
        st.dataframe(out, width='stretch', hide_index=True)
        st.download_button('Unduh hasil (CSV)', out.to_csv(index=False).encode('utf-8'), 'hasil_prediksi.csv', 'text/csv')
    else:
        st.info('Unggah beberapa foto untuk menilainya sekaligus.')
