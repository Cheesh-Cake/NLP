import streamlit as st
import pandas as pd
from bertopic import BERTopic
from umap import UMAP
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer
import plotly.express as px

# Konfigurasi Halaman Web
st.set_page_config(page_title="Global Conflict News Tracker", page_icon="🌍", layout="wide")

# --- LOAD DATASET ---
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("dataset.csv") 
        return df
    except Exception as e:
        st.error(f"Gagal membaca file CSV: {e}")
        return pd.DataFrame()

# --- PENGATURAN SIDEBAR ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/814/814513.png", width=100)
    st.title("Control Panel")
    st.markdown("Atur parameter klastering di sini.")
    
    st.markdown("---")
    # FITUR UPLOAD DATA KUSTOM
    uploaded_file = st.file_uploader("📂 Upload Dataset Sendiri (CSV)", type=["csv"])
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.success("Dataset kustom berhasil dimuat!")
    else:
        df = load_data()
    
    st.markdown("---")
    
    if not df.empty and 'Region' in df.columns:
        region_filter = st.selectbox("🌍 Region Filter", ["All"] + list(df['Region'].unique()))
    else:
        region_filter = "All"
        
    min_cluster = st.slider("🔍 Minimum Cluster Size", min_value=2, max_value=50, value=15)
    run_btn = st.button("🚀 Run Clustering", use_container_width=True)
    
    st.markdown("---")
    st.markdown("**Tim Pengembang:**\n- Randy Adika Fathoni\n- Achmad Sanusi")

# --- LAYAR UTAMA (HEADER) ---
st.title("🌍 Global Conflict News Tracker")
st.markdown("*Automated Topic Modeling and Document Clustering of International Crisis Reports*")
st.markdown("---")

# --- PEMBUATAN TAB NAVIGASI ---
tab1, tab2, tab3 = st.tabs(["📊 Analytics Dashboard", "📰 Data Explorer", "ℹ️ Project Info"])

with tab3:
    st.header("Tentang Proyek Ini")
    st.write("""
    **Global Conflict News Tracker** adalah sebuah sistem cerdas berbasis *Natural Language Processing* (NLP) yang dirancang untuk mengatasi masalah *information overload* pada aliran berita krisis internasional. 
    
    **Ide Utama & Topik Proyek:**
    Setiap harinya, ribuan artikel berita diterbitkan mengenai berbagai konflik di seluruh dunia—mulai dari krisis Timur Tengah, ketegangan di Eropa Timur, hingga isu keamanan global lainnya. Bagi analis geopolitik, jurnalis, maupun masyarakat umum, memilah dan memahami benang merah dari lautan informasi ini secara manual adalah tugas yang memakan waktu dan hampir mustahil.
    
    Oleh karena itu, proyek ini dibangun untuk memecahkan masalah tersebut dengan memanfaatkan kecerdasan buatan. Kami menggunakan algoritma pemodelan topik canggih bernama **BERTopic** untuk membaca, memahami konteks makna secara semantik, dan mengelompokkan teks berita mentah menjadi klaster-klaster topik secara otomatis (*Topic Modeling & Clustering*). 
    
    **Teknologi yang Digunakan:**
    - **Sentence Transformers:** Mengubah teks kata-kata berita menjadi representasi vektor numerik (*embeddings*) agar AI memahami maknanya.
    - **UMAP (Uniform Manifold Approximation and Projection):** Mereduksi dimensi data yang kompleks agar dapat dikelompokkan dengan lebih efisien tanpa kehilangan struktur informasi penting.
    - **HDBSCAN:** Algoritma *clustering* yang mencari kelompok berita dengan kepadatan tinggi dan membuang berita-berita terisolasi sebagai *noise*, sehingga hasil topik lebih akurat.
    
    Melalui *dashboard* interaktif ini, pengguna dapat mengunggah *dataset* mereka sendiri, memfilter wilayah konflik, dan melihat analisis tren isu global terkini secara aktual dan ringkas.
    """)

with tab2:
    st.header("Raw Data Explorer")
    if df.empty:
        st.warning("Dataset kosong. Silakan upload file CSV di *sidebar*.")
    else:
        st.dataframe(df, use_container_width=True, height=500)

with tab1:
    if run_btn:
        with st.spinner('Menjalankan AI Model dan melakukan clustering data...'):
            filtered_df = df if region_filter == "All" else df[df['Region'] == region_filter]
            
            if len(filtered_df) < 5:
                st.warning("Data terlalu sedikit untuk di-cluster. Pilih region lain.")
            else:
                # Arsitektur BERTopic
                embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
                umap_model = UMAP(n_neighbors=5, n_components=2, metric='cosine', random_state=42)
                hdbscan_model = HDBSCAN(min_cluster_size=min_cluster, metric='euclidean', cluster_selection_method='eom')
                
                topic_model = BERTopic(
                    embedding_model=embedding_model, 
                    umap_model=umap_model, 
                    hdbscan_model=hdbscan_model,
                    language="english"
                )
                
                # Training model
                topics, probs = topic_model.fit_transform(filtered_df['Headline'].tolist())
                filtered_df['Topic'] = topics
                
                # METRIK ANGKA
                st.subheader("Ringkasan Eksekutif")
                col1, col2, col3 = st.columns(3)
                col1.metric("Total Artikel Dianalisis", len(filtered_df))
                col2.metric("Jumlah Topik Ditemukan", len(set(topics)) - (1 if -1 in topics else 0))
                col3.metric("Artikel Noise (Dibuang)", topics.count(-1))
                
                st.markdown("---")
                
                # GRAFIK VISUALISASI
                st.subheader("Distribusi Topik Berita")
                topic_counts = filtered_df[filtered_df['Topic'] != -1]['Topic'].value_counts().reset_index()
                topic_counts.columns = ['Topic', 'Count']
                
                # Menarik kata kunci asli dari mesin BERTopic
                topic_info = topic_model.get_topic_info()
                topic_mapping = dict(zip(topic_info['Topic'], topic_info['Name']))
                topic_counts['Topic Name'] = topic_counts['Topic'].map(topic_mapping)
                
                fig = px.bar(topic_counts, x='Topic Name', y='Count', color='Topic Name', 
                             title="Jumlah Artikel per Topik Utama (Berdasarkan Kata Kunci)")
                st.plotly_chart(fig, use_container_width=True)
                
                # KESIMPULAN / CONCLUSION DYNAMIC
                st.markdown("---")
                st.subheader("💡 Analytical Conclusion")
                
                top_topics = topic_counts.head(2)
                if not top_topics.empty:
                    top_1_name = top_topics.iloc[0]['Topic Name']
                    top_1_count = top_topics.iloc[0]['Count']
                    
                    kesimpulan = f"Berdasarkan hasil pemrosesan **Natural Language Processing (NLP)** terhadap **{len(filtered_df)} artikel**, algoritma secara otomatis menemukan bahwa diskursus utama didominasi oleh topik **{top_1_name}** dengan total **{top_1_count} artikel berita**."
                    
                    if len(top_topics) > 1:
                        top_2_name = top_topics.iloc[1]['Topic Name']
                        top_2_count = top_topics.iloc[1]['Count']
                        kesimpulan += f" Selain itu, topik terbesar kedua yang paling banyak mendapat sorotan adalah **{top_2_name}** sebanyak **{top_2_count} artikel**."
                    
                    st.success(kesimpulan)
                    st.info("Sistem AI secara cerdas telah membuang artikel-artikel *noise* (berita yang tidak memiliki korelasi kuat dengan kelompok manapun). Dengan demikian, visualisasi di atas murni merepresentasikan isu-isu krisis global yang memiliki kepadatan dan sentralitas pembahasan tertinggi dari keseluruhan *dataset*.")
                else:
                    st.write("Belum ada cukup data untuk menarik kesimpulan yang signifikan.")
                
                # TABEL HASIL CLUSTERING
                st.markdown("---")
                st.subheader("Hasil Pengelompokan Berita (Raw Data)")
                st.dataframe(filtered_df[['Date', 'Region', 'Topic', 'Headline']], use_container_width=True)
                
    else:
        st.info("👈 Silakan atur parameter di sebelah kiri dan klik tombol **Run Clustering** untuk melihat analitik.") 