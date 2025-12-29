"""
Módulo Bootstrap ML
Implementación del método Bootstrap para modelos de Machine Learning
Proyecto Final - Estadística Computacional
"""

import numpy as np
from sklearn.base import clone
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from typing import Tuple, Dict, List


class BootstrapML:
    """
    Clase para implementar el método Bootstrap en modelos de Machine Learning.
    
    El Bootstrap permite estimar la variabilidad del modelo mediante remuestreo
    con reemplazo, generando intervalos de confianza para las predicciones.
    
    Parameters
    ----------
    base_model : estimator
        Modelo de scikit-learn a usar (ej. RandomForestRegressor)
    n_iterations : int, default=500
        Número de iteraciones Bootstrap (mínimo 100)
    confidence_level : float, default=0.95
        Nivel de confianza para intervalos (entre 0 y 1)
    random_state : int, default=None
        Semilla para reproducibilidad
        
    Attributes
    ----------
    models_ : list
        Lista de modelos entrenados en cada iteración Bootstrap
    oob_scores_ : list
        Scores Out-of-Bag de cada iteración
    """
    
    def __init__(
        self, 
        base_model, 
        n_iterations: int = 500,
        confidence_level: float = 0.95,
        random_state: int = None
    ):
        if n_iterations < 100:
            raise ValueError("El número de iteraciones debe ser al menos 100")
        if not 0 < confidence_level < 1:
            raise ValueError("El nivel de confianza debe estar entre 0 y 1")
            
        self.base_model = base_model
        self.n_iterations = n_iterations
        self.confidence_level = confidence_level
        self.random_state = random_state
        self.models_ = []
        self.oob_scores_ = []
        
    def _generate_bootstrap_sample(
        self, 
        X: np.ndarray, 
        y: np.ndarray, 
        random_state: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Genera una muestra bootstrap mediante remuestreo con reemplazo.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Matriz de características
        y : array-like, shape (n_samples,)
            Vector objetivo
        random_state : int
            Semilla aleatoria para reproducibilidad
            
        Returns
        -------
        X_boot : array
            Muestra bootstrap de X
        y_boot : array
            Muestra bootstrap de y
        indices : array
            Índices seleccionados en el remuestreo
        """
        np.random.seed(random_state)
        n_samples = X.shape[0]
        
        # Remuestreo CON REEMPLAZO (requisito Bootstrap)
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        
        return X[indices], y[indices], indices
    
    def fit(self, X: np.ndarray, y: np.ndarray, verbose: bool = True):
        """
        Entrena múltiples modelos con muestras Bootstrap.
        
        Para cada iteración:
        1. Genera muestra bootstrap con reemplazo
        2. Entrena un modelo independiente
        3. Calcula score Out-of-Bag (OOB)
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Datos de entrenamiento
        y : array-like, shape (n_samples,)
            Variable objetivo
        verbose : bool, default=True
            Mostrar progreso del entrenamiento
            
        Returns
        -------
        self : BootstrapML
            Instancia entrenada
        """
        self.models_ = []
        self.oob_scores_ = []
        
        if verbose:
            print(f"Iniciando entrenamiento Bootstrap con {self.n_iterations} iteraciones...")
        
        for i in range(self.n_iterations):
            if verbose and (i + 1) % 50 == 0:
                print(f"  Iteración {i + 1}/{self.n_iterations}")
            
            # Generar muestra bootstrap
            seed = self.random_state + i if self.random_state is not None else None
            X_boot, y_boot, boot_indices = self._generate_bootstrap_sample(X, y, seed)
            
            # Clonar y entrenar modelo
            model = clone(self.base_model)
            model.fit(X_boot, y_boot)
            self.models_.append(model)
            
            # Calcular OOB score (usando observaciones no seleccionadas)
            oob_mask = np.ones(len(y), dtype=bool)
            oob_mask[boot_indices] = False
            oob_indices = np.where(oob_mask)[0]
            
            if len(oob_indices) > 0:
                oob_pred = model.predict(X[oob_indices])
                oob_score = r2_score(y[oob_indices], oob_pred)
                self.oob_scores_.append(oob_score)
        
        if verbose:
            print(f"✓ Entrenamiento completado: {len(self.models_)} modelos entrenados")
            if self.oob_scores_:
                print(f"  OOB Score promedio: {np.mean(self.oob_scores_):.4f}")
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Genera predicciones usando el promedio de todos los modelos Bootstrap.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Datos para predecir
            
        Returns
        -------
        predictions : array, shape (n_samples,)
            Predicciones promedio
        """
        if not self.models_:
            raise ValueError("El modelo debe ser entrenado antes de predecir")
        
        all_predictions = np.array([model.predict(X) for model in self.models_])
        return np.mean(all_predictions, axis=0)
    
    def predict_with_intervals(
        self, 
        X: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Genera predicciones con intervalos de confianza usando método percentil.
        
        El método percentil construye intervalos usando los percentiles de la
        distribución empírica Bootstrap:
        IC = [percentil α/2, percentil 1-α/2]
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Datos para predecir
            
        Returns
        -------
        predictions : array
            Predicciones promedio
        lower_bound : array
            Límite inferior del intervalo de confianza
        upper_bound : array
            Límite superior del intervalo de confianza
        std_pred : array
            Desviación estándar de las predicciones
        """
        if not self.models_:
            raise ValueError("El modelo debe ser entrenado antes de predecir")
        
        # Recolectar predicciones de TODOS los modelos Bootstrap
        all_predictions = np.array([model.predict(X) for model in self.models_])
        
        # Calcular estadísticas
        predictions = np.mean(all_predictions, axis=0)
        std_pred = np.std(all_predictions, axis=0)
        
        # Método PERCENTIL para intervalos de confianza
        alpha = 1 - self.confidence_level
        lower_percentile = (alpha / 2) * 100
        upper_percentile = (1 - alpha / 2) * 100
        
        lower_bound = np.percentile(all_predictions, lower_percentile, axis=0)
        upper_bound = np.percentile(all_predictions, upper_percentile, axis=0)
        
        return predictions, lower_bound, upper_bound, std_pred
    
    def calculate_metrics(
        self, 
        X_test: np.ndarray, 
        y_test: np.ndarray
    ) -> Dict[str, Dict[str, float]]:
        """
        Calcula métricas de desempeño con distribuciones Bootstrap.
        
        Para cada modelo Bootstrap se calculan:
        - RMSE (Root Mean Squared Error)
        - MAE (Mean Absolute Error)
        - R² (Coeficiente de determinación)
        
        Parameters
        ----------
        X_test : array-like
            Datos de prueba
        y_test : array-like
            Valores reales
            
        Returns
        -------
        metrics : dict
            Diccionario con media, std y distribución de cada métrica
        """
        if not self.models_:
            raise ValueError("El modelo debe ser entrenado antes de calcular métricas")
        
        rmse_scores = []
        mae_scores = []
        r2_scores = []
        
        for model in self.models_:
            y_pred = model.predict(X_test)
            rmse_scores.append(np.sqrt(mean_squared_error(y_test, y_pred)))
            mae_scores.append(mean_absolute_error(y_test, y_pred))
            r2_scores.append(r2_score(y_test, y_pred))
        
        return {
            'rmse': {
                'mean': np.mean(rmse_scores),
                'std': np.std(rmse_scores),
                'distribution': rmse_scores
            },
            'mae': {
                'mean': np.mean(mae_scores),
                'std': np.std(mae_scores),
                'distribution': mae_scores
            },
            'r2': {
                'mean': np.mean(r2_scores),
                'std': np.std(r2_scores),
                'distribution': r2_scores
            }
        }
    
    def get_feature_importance(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calcula importancia de características con variabilidad Bootstrap.
        
        Returns
        -------
        mean_importance : array
            Importancia promedio de cada característica
        std_importance : array
            Desviación estándar de la importancia
        """
        if not self.models_:
            raise ValueError("El modelo debe ser entrenado primero")
        
        # Verificar que el modelo tenga feature_importances_
        if not hasattr(self.models_[0], 'feature_importances_'):
            raise AttributeError("El modelo base no tiene feature_importances_")
        
        importances = np.array([model.feature_importances_ for model in self.models_])
        mean_importance = np.mean(importances, axis=0)
        std_importance = np.std(importances, axis=0)
        
        return mean_importance, std_importance