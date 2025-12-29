"""
Aplicación Streamlit para Predicción de Calidad de Vino
con Random Forest y Remuestreo Bootstrap

Proyecto Final - Estadística Computacional
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from bootstrap_ml import BootstrapML
import time

# Configuración de página
st.set_page_config(
    page_title="Predicción de Calidad de Vino con Bootstrap",
    page_icon="🍷",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Configuración de estilo para gráficos
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 100

# ============================================================================
# FUNCIONES AUXILIARES
# ============================================================================

@st.cache_data
def load_example_data():
    """Carga el dataset de ejemplo de vino"""
    try:
        df = pd.read_csv('winequality-red.csv', sep=';')
        return df
    except:
        st.warning("No se encontró el archivo winequality-red.csv. Usando datos sintéticos.")
        np.random.seed(42)
        n_samples = 1599
        df = pd.DataFrame({
            'fixed acidity': np.random.normal(8.3, 1.7, n_samples),
            'volatile acidity': np.random.normal(0.53, 0.18, n_samples),
            'citric acid': np.random.normal(0.27, 0.19, n_samples),
            'residual sugar': np.random.normal(2.5, 1.4, n_samples),
            'chlorides': np.random.normal(0.09, 0.05, n_samples),
            'free sulfur dioxide': np.random.normal(15.9, 10.5, n_samples),
            'total sulfur dioxide': np.random.normal(46.5, 32.9, n_samples),
            'density': np.random.normal(0.9967, 0.0019, n_samples),
            'pH': np.random.normal(3.31, 0.15, n_samples),
            'sulphates': np.random.normal(0.66, 0.17, n_samples),
            'alcohol': np.random.normal(10.4, 1.1, n_samples),
        })
        df['quality'] = (
            0.3 * df['alcohol'] - 
            0.5 * df['volatile acidity'] + 
            0.1 * df['sulphates'] + 
            np.random.normal(0, 0.5, n_samples)
        ).clip(3, 8).round()
        return df

def validate_csv(df):
    """Valida que el CSV tenga el formato correcto"""
    if 'quality' not in df.columns:
        return False, "El CSV debe contener una columna 'quality'"
    if df.isnull().any().any():
        return False, "El CSV contiene valores faltantes (NaN)"
    if not all(df.dtypes.apply(lambda x: np.issubdtype(x, np.number))):
        return False, "Todas las columnas deben ser numéricas"
    return True, "CSV válido"

def plot_error_distribution(y_true, models, X_test):
    """Grafica la distribución de errores Bootstrap"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    all_errors = []
    for model in models:
        y_pred = model.predict(X_test)
        errors = y_pred - y_true
        all_errors.extend(errors)
    
    axes[0].hist(all_errors, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0].axvline(0, color='red', linestyle='--', linewidth=2, label='Error = 0')
    axes[0].axvline(np.mean(all_errors), color='green', linestyle='--', 
                    linewidth=2, label=f'Media = {np.mean(all_errors):.3f}')
    axes[0].set_xlabel('Error (Predicho - Real)', fontsize=12)
    axes[0].set_ylabel('Frecuencia', fontsize=12)
    axes[0].set_title('Distribución de Errores Bootstrap', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    from scipy import stats
    stats.probplot(all_errors, dist="norm", plot=axes[1])
    axes[1].set_title('Q-Q Plot (Normalidad de Errores)', fontsize=14, fontweight='bold')
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    return fig

def plot_metrics_distribution(metrics_boot, metrics_trad):
    """Grafica distribuciones de métricas Bootstrap vs Tradicional"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    metrics = ['rmse', 'mae', 'r2']
    titles = ['RMSE', 'MAE', 'R²']
    colors = ['coral', 'lightgreen', 'plum']
    
    for ax, metric, title, color in zip(axes, metrics, titles, colors):
        distribution = metrics_boot[metric]['distribution']
        mean_val = metrics_boot[metric]['mean']
        std_val = metrics_boot[metric]['std']
        trad_val = metrics_trad[metric]
        
        ax.hist(distribution, bins=30, alpha=0.7, color=color, edgecolor='black')
        ax.axvline(mean_val, color='blue', linestyle='--', linewidth=2, 
                   label=f'Bootstrap: {mean_val:.4f}')
        ax.axvline(trad_val, color='red', linestyle='--', linewidth=2,
                   label=f'Tradicional: {trad_val:.4f}')
        ax.set_xlabel(title, fontsize=12)
        ax.set_ylabel('Frecuencia', fontsize=12)
        ax.set_title(f'Distribución de {title}\n(std: {std_val:.4f})', 
                     fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    return fig

def plot_confidence_intervals(y_true, y_pred, lower, upper, n_samples=50):
    """Grafica intervalos de confianza para muestra de observaciones"""
    indices = np.random.choice(len(y_true), min(n_samples, len(y_true)), replace=False)
    indices = sorted(indices)
    
    fig, ax = plt.subplots(figsize=(16, 8))
    
    x_pos = np.arange(len(indices))
    
    ax.errorbar(x_pos, y_pred[indices],
                yerr=[y_pred[indices] - lower[indices], upper[indices] - y_pred[indices]],
                fmt='o', color='blue', alpha=0.6, ecolor='lightblue', 
                elinewidth=3, capsize=5, label='Predicción con IC 95%')
    
    ax.scatter(x_pos, y_true[indices], color='red', s=100, alpha=0.7, 
               marker='D', label='Valor Real', zorder=5)
    
    ax.set_xlabel('Índice de Observación', fontsize=12)
    ax.set_ylabel('Calidad del Vino', fontsize=12)
    ax.set_title(f'Intervalos de Confianza Bootstrap (95%) - {len(indices)} observaciones', 
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3, axis='y')
    plt.tight_layout()
    
    return fig

def plot_interval_width_analysis(lower, upper, y_true, y_pred):
    """Analiza relación entre ancho de IC y error"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    ic_width = upper - lower
    errors = np.abs(y_pred - y_true)
    
    axes[0].hist(ic_width, bins=30, alpha=0.7, color='purple', edgecolor='black')
    axes[0].axvline(np.mean(ic_width), color='red', linestyle='--', linewidth=2,
                    label=f'Media: {np.mean(ic_width):.3f}')
    axes[0].set_xlabel('Ancho del Intervalo de Confianza', fontsize=12)
    axes[0].set_ylabel('Frecuencia', fontsize=12)
    axes[0].set_title('Distribución del Ancho de IC', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    axes[1].scatter(ic_width, errors, alpha=0.5, color='teal')
    z = np.polyfit(ic_width, errors, 1)
    p = np.poly1d(z)
    axes[1].plot(ic_width, p(ic_width), "r--", linewidth=2,
                 label=f'Correlación: {np.corrcoef(ic_width, errors)[0,1]:.3f}')
    axes[1].set_xlabel('Ancho del IC', fontsize=12)
    axes[1].set_ylabel('Error Absoluto', fontsize=12)
    axes[1].set_title('Relación: Ancho de IC vs Error de Predicción', 
                      fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    return fig

def plot_feature_importance(mean_importance, std_importance, feature_names):
    """Grafica importancia de características con variabilidad Bootstrap"""
    indices = np.argsort(mean_importance)[::-1]
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    y_pos = np.arange(len(feature_names))
    ax.barh(y_pos, mean_importance[indices], xerr=std_importance[indices],
            alpha=0.7, color='steelblue', edgecolor='black', capsize=5)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.invert_yaxis()
    ax.set_xlabel('Importancia Media', fontsize=12)
    ax.set_title('Importancia de Características con Incertidumbre Bootstrap', 
                 fontsize=14, fontweight='bold')
    ax.grid(alpha=0.3, axis='x')
    
    plt.tight_layout()
    return fig

# ============================================================================
# INTERFAZ PRINCIPAL
# ============================================================================

st.title("🍷 Predicción de Calidad de Vino con Bootstrap + Random Forest")
st.markdown("---")
st.markdown("""
Esta aplicación implementa el **método Bootstrap** para cuantificar la incertidumbre 
en predicciones de calidad de vino usando **Random Forest**.

**Proyecto Final - Estadística Computacional**
""")

# ============================================================================
# SIDEBAR: CONFIGURACIÓN
# ============================================================================

st.sidebar.header("⚙️ Configuración")

st.sidebar.subheader("1️⃣ Datos")
data_option = st.sidebar.radio(
    "Selecciona origen de datos:",
    ["Dataset de ejemplo", "Subir CSV personalizado"]
)

df = None
if data_option == "Subir CSV personalizado":
    uploaded_file = st.sidebar.file_uploader(
        "Sube tu archivo CSV",
        type=['csv'],
        help="El CSV debe contener una columna 'quality' y el resto de columnas numéricas"
    )
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            is_valid, msg = validate_csv(df)
            if is_valid:
                st.sidebar.success(f"✓ {msg}")
            else:
                st.sidebar.error(f"✗ {msg}")
                df = None
        except Exception as e:
            st.sidebar.error(f"Error al cargar CSV: {e}")
else:
    df = load_example_data()
    st.sidebar.success("✓ Dataset de ejemplo cargado")

if df is not None:
    with st.sidebar.expander("📊 Info del Dataset"):
        st.write(f"**Observaciones:** {df.shape[0]}")
        st.write(f"**Características:** {df.shape[1] - 1}")
        st.write(f"**Variable objetivo:** quality")

st.sidebar.subheader("2️⃣ Random Forest")
n_estimators = st.sidebar.slider("Número de árboles", 50, 200, 100, 10)
max_depth = st.sidebar.slider("Profundidad máxima", 5, 30, 15, 1)

st.sidebar.subheader("3️⃣ Bootstrap")
n_bootstrap = st.sidebar.slider("Iteraciones Bootstrap", 100, 1000, 500, 50)
confidence_level = st.sidebar.select_slider("Nivel de confianza", [0.90, 0.95, 0.99], value=0.95)

st.sidebar.subheader("4️⃣ División de Datos")
test_size = st.sidebar.slider("Porcentaje de prueba", 0.1, 0.4, 0.2, 0.05)

st.sidebar.markdown("---")
train_button = st.sidebar.button("🚀 ENTRENAR MODELOS", type="primary")

# ============================================================================
# ÁREA PRINCIPAL
# ============================================================================

if df is None:
    st.info("👈 Por favor, carga un dataset desde el sidebar para comenzar")
    st.stop()

tab1, tab2, tab3 = st.tabs(["📊 Datos", "🔬 Resultados", "📥 Exportar"])

with tab1:
    st.header("Exploración del Dataset")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Vista previa")
        st.dataframe(df.head(10), width='stretch')
    
    with col2:
        st.subheader("Estadísticas descriptivas")
        st.dataframe(df.describe(), width='stretch')
    
    st.subheader("Distribución de la variable objetivo (quality)")
    fig, ax = plt.subplots(figsize=(10, 4))
    df['quality'].value_counts().sort_index().plot(kind='bar', ax=ax, color='steelblue', edgecolor='black')
    ax.set_xlabel('Calidad', fontsize=12)
    ax.set_ylabel('Frecuencia', fontsize=12)
    ax.set_title('Distribución de Calidad del Vino', fontsize=14, fontweight='bold')
    ax.grid(alpha=0.3, axis='y')
    st.pyplot(fig)

with tab2:
    if not train_button:
        st.info("👈 Configura los parámetros y presiona 'ENTRENAR MODELOS' en el sidebar")
        st.stop()
    
    st.header("Resultados del Entrenamiento")
    
    X = df.drop('quality', axis=1).values
    y = df['quality'].values
    feature_names = df.drop('quality', axis=1).columns.tolist()
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    
    st.info(f"📊 Datos divididos: {len(X_train)} entrenamiento, {len(X_test)} prueba")
    
    st.subheader("1️⃣ Modelo Tradicional (Baseline)")
    
    with st.spinner("Entrenando modelo tradicional..."):
        start_time = time.time()
        model_trad = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
            n_jobs=-1
        )
        model_trad.fit(X_train, y_train)
        time_trad = time.time() - start_time
        
        y_pred_trad = model_trad.predict(X_test)
        
        metrics_trad = {
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred_trad)),
            'mae': mean_absolute_error(y_test, y_pred_trad),
            'r2': r2_score(y_test, y_pred_trad)
        }
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("RMSE", f"{metrics_trad['rmse']:.4f}")
    col2.metric("MAE", f"{metrics_trad['mae']:.4f}")
    col3.metric("R²", f"{metrics_trad['r2']:.4f}")
    col4.metric("Tiempo", f"{time_trad:.2f}s")
    
    st.subheader("2️⃣ Modelo Bootstrap")
    
    progress_bar = st.progress(0, text="Inicializando Bootstrap...")
    status_text = st.empty()
    
    try:
        start_time = time.time()
        
        bootstrap_model = BootstrapML(
            base_model=RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                n_jobs=-1
            ),
            n_iterations=n_bootstrap,
            confidence_level=confidence_level,
            random_state=42
        )
        
        bootstrap_model.fit(X_train, y_train, verbose=False)
        
        for i in range(n_bootstrap):
            if (i + 1) % 10 == 0 or i == n_bootstrap - 1:
                progress = (i + 1) / n_bootstrap
                progress_bar.progress(progress, text=f"Iteración {i + 1}/{n_bootstrap}")
                status_text.text(f"Progreso: {progress*100:.1f}% completado")
        
        time_boot = time.time() - start_time
        
        y_pred_boot, lower, upper, std_pred = bootstrap_model.predict_with_intervals(X_test)
        metrics_boot = bootstrap_model.calculate_metrics(X_test, y_test)
        
        progress_bar.empty()
        status_text.empty()
        st.success(f"✓ Entrenamiento Bootstrap completado en {time_boot:.1f}s")
        
    except Exception as e:
        progress_bar.empty()
        status_text.empty()
        st.error(f"Error durante el entrenamiento Bootstrap: {e}")
        st.stop()
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("RMSE", f"{metrics_boot['rmse']['mean']:.4f}", 
                f"±{metrics_boot['rmse']['std']:.4f}")
    col2.metric("MAE", f"{metrics_boot['mae']['mean']:.4f}",
                f"±{metrics_boot['mae']['std']:.4f}")
    col3.metric("R²", f"{metrics_boot['r2']['mean']:.4f}",
                f"±{metrics_boot['r2']['std']:.4f}")
    col4.metric("Tiempo", f"{time_boot:.1f}s",
                f"{time_boot/time_trad:.0f}x más lento")
    
    st.subheader("3️⃣ Comparación de Modelos")
    
    comparison_df = pd.DataFrame({
        'Métrica': ['RMSE', 'MAE', 'R²', 'Tiempo (s)'],
        'Tradicional': [
            f"{metrics_trad['rmse']:.4f}",
            f"{metrics_trad['mae']:.4f}",
            f"{metrics_trad['r2']:.4f}",
            f"{time_trad:.2f}"
        ],
        'Bootstrap (Media)': [
            f"{metrics_boot['rmse']['mean']:.4f}",
            f"{metrics_boot['mae']['mean']:.4f}",
            f"{metrics_boot['r2']['mean']:.4f}",
            f"{time_boot:.2f}"
        ],
        'Bootstrap (Std)': [
            f"{metrics_boot['rmse']['std']:.4f}",
            f"{metrics_boot['mae']['std']:.4f}",
            f"{metrics_boot['r2']['std']:.4f}",
            "-"
        ]
    })
    
    st.dataframe(comparison_df, width='stretch', hide_index=True)
    
    st.subheader("4️⃣ Visualizaciones")
    
    st.markdown("**Distribución de Errores Bootstrap**")
    fig1 = plot_error_distribution(y_test, bootstrap_model.models_, X_test)
    st.pyplot(fig1)
    
    st.markdown("**Distribución de Métricas: Bootstrap vs Tradicional**")
    fig2 = plot_metrics_distribution(metrics_boot, metrics_trad)
    st.pyplot(fig2)
    
    st.markdown("**Intervalos de Confianza por Observación**")
    n_show = st.slider("Número de observaciones a mostrar:", 20, 100, 50)
    fig3 = plot_confidence_intervals(y_test, y_pred_boot, lower, upper, n_show)
    st.pyplot(fig3)
    
    st.markdown("**Análisis del Ancho de Intervalos de Confianza**")
    fig4 = plot_interval_width_analysis(lower, upper, y_test, y_pred_boot)
    st.pyplot(fig4)
    
    coverage = np.mean((y_test >= lower) & (y_test <= upper))
    st.info(f"📊 **Cobertura empírica:** {coverage*100:.1f}% (nominal: {confidence_level*100:.0f}%)")
    
    st.markdown("**Importancia de Características con Variabilidad Bootstrap**")
    mean_imp, std_imp = bootstrap_model.get_feature_importance()
    fig5 = plot_feature_importance(mean_imp, std_imp, feature_names)
    st.pyplot(fig5)
    
    st.session_state['results'] = {
        'y_test': y_test,
        'y_pred_boot': y_pred_boot,
        'lower': lower,
        'upper': upper,
        'metrics_trad': metrics_trad,
        'metrics_boot': metrics_boot,
        'feature_names': feature_names,
        'mean_importance': mean_imp,
        'std_importance': std_imp,
        'figures': [fig1, fig2, fig3, fig4, fig5]
    }

with tab3:
    st.header("Exportar Resultados")
    
    if 'results' not in st.session_state:
        st.info("Primero debes entrenar los modelos en la pestaña 'Resultados'")
        st.stop()
    
    results = st.session_state['results']
    
    st.subheader("1️⃣ Tabla de Predicciones con Intervalos de Confianza")
    
    predictions_df = pd.DataFrame({
        'Índice': range(len(results['y_test'])),
        'Valor Real': results['y_test'],
        'Predicción': results['y_pred_boot'],
        'IC Inferior': results['lower'],
        'IC Superior': results['upper'],
        'Ancho IC': results['upper'] - results['lower'],
        'Error Absoluto': np.abs(results['y_pred_boot'] - results['y_test']),
        'Dentro IC': ((results['y_test'] >= results['lower']) & 
                      (results['y_test'] <= results['upper']))
    })
    
    st.dataframe(predictions_df, width='stretch')
    
    csv = predictions_df.to_csv(index=False)
    st.download_button(
        label="📥 Descargar Predicciones (CSV)",
        data=csv,
        file_name="predicciones_bootstrap.csv",
        mime="text/csv"
    )

st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p><strong>🍷 Predicción de Calidad de Vino con Bootstrap + Random Forest</strong></p>
    <p>Proyecto Final - Estadística Computacional | Diciembre 2024</p>
</div>
""", unsafe_allow_html=True)