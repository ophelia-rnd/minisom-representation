import numpy as np

from minisom import MiniSom
from minisom_representation.som_hyperparameter import calc_som_hyparams
from typing import Literal

class SomRepresentation():

    def __init__(self, d1, d2, sigma=1.0, topology="rectangular", learning_rate=0.5,
                    decay_function="asymptotic_decay", sigma_decay_function="asymptotic_decay",
                    neighborhood_function='gaussian', activation_distance='euclidean',
                    distance_map_scaling:Literal["mean", "sum"]="mean",
                    random_seed=None, verbose=False):
        self.d1 = d1
        self.d2 = d2
        self.sigma = sigma
        self.topology = topology
        self.learning_rate = learning_rate
        self.decay_function = decay_function
        self.sigma_decay_function = sigma_decay_function
        self.neighborhood_function = neighborhood_function
        self.activation_distance = activation_distance
        self.distance_map_scaling = distance_map_scaling
        self.random_seed = random_seed
        self.verbose = verbose

    @classmethod
    def with_derived_params(cls, X, initial_sigma_factor=2.0, **kwargs):
        """Derives grid shape (d1, d2) and sigma from X, allowing explicit keyword overrides."""
        derived_params = calc_som_hyparams(
            X,
            initial_sigma_factor=initial_sigma_factor,
            verbose=kwargs.get("verbose", False),
        )
        return cls(**{**derived_params, **kwargs})

    @property
    def som(self):
        self.__require_fitted()
        return self.som_

    @property
    def distance_map(self):
        self.__require_fitted()
        return self.distance_map_

    @property
    def activation_map(self):
        self.__require_fitted()
        return self.activation_map_.astype(int)

    @property
    def unique_b2mu_edges_counts_distances(self):
        """Returns a tuple of unique edges (a1 b1 a2 b2), counts, and distances"""
        self.__require_fitted()
        return self.unique_b2mu_edges_, self.unique_b2mu_counts_, self.unique_b2mu_distances_

    @property
    def quantization_error(self):
        self.__require_fitted()
        return self.QE_

    @property
    def topographic_error(self):
        self.__require_fitted()
        return self.TE_

    @property
    def topographic_error_hops_sum(self):
        self.__require_fitted()
        return self.TE_hops_sum_

    @property
    def topographic_error_hops_max(self):
        self.__require_fitted()
        return self.TE_hops_max_

    def fit_online(self, X, num_iteration=20, use_epochs=True, random_order=True):
        self.fit_type_ = "online"
        self.fit_hyperparams_ = {
            "num_iteration": num_iteration,
            "use_epochs": use_epochs,
            "random_order": random_order,
            "verbose": self.verbose
        }
        self.__fit(X, minisom_fit_method=MiniSom.train, minisom_fit_hyperparams=self.fit_hyperparams_)
        return self

    def fit_offline(self, X, num_iteration=20):
        self.fit_type_ = "offline"
        self.fit_hyperparams_ = {
            "num_iteration": num_iteration,
            "verbose": self.verbose
        }
        self.__fit(X, minisom_fit_method=MiniSom.train_batch_offline, minisom_fit_hyperparams=self.fit_hyperparams_)
        return self

    def __fit(self, X, minisom_fit_method, minisom_fit_hyperparams):

        minisom_hyperparams = {
            "input_len": X.shape[1],
            "x": self.d1,
            "y": self.d2,
            "sigma": self.sigma,
            "topology": self.topology,
            "learning_rate": self.learning_rate,
            "decay_function": self.decay_function,
            "sigma_decay_function": self.sigma_decay_function,
            "neighborhood_function": self.neighborhood_function,
            "activation_distance": self.activation_distance,
            "random_seed": self.random_seed
        }

        som = MiniSom(**minisom_hyperparams)
        som.random_weights_init(X)
        minisom_fit_method(som, X, **minisom_fit_hyperparams)

        self.node_weights_ = som.get_weights().copy()
        self.component_size_ = self.node_weights_.shape[2]
        self.distance_map_ = som.distance_map(scaling=self.distance_map_scaling).copy()
        self.activation_map_ = som.activation_response(X).copy()
        self.lattice_shape_ = self.distance_map_.shape
        self.rows_, self.cols_ = self.distance_map_.shape

        self.QE_ = som.quantization_error(X)
        self.TE_ = som.topographic_error(X)
        self.som_ = som

        unique_b2mu_edges, unique_b2mu_counts, unique_b2mu_distances = self._calc_unique_b2mu_edges_counts_distances(X)

        self.unique_b2mu_edges_ = unique_b2mu_edges
        self.unique_b2mu_counts_ = unique_b2mu_counts
        self.unique_b2mu_distances_ = unique_b2mu_distances

        self.TE_hops_sum_, self.TE_hops_max_ = self._calc_topographic_error_hops()

        self.fitted_ = True

        if self.verbose:
            print("\n", "An SOM representation has been fitted as follows:")
            print("-------------------------------------------------------", "\n")
            print("Fit strategy:", self.fit_type_, "\n")
            print("Hyperparameters of SOM:", "\n")
            print({
                **minisom_hyperparams,
                **minisom_fit_hyperparams
            }, "\n")

            print("Quality of SOM:", "\n")
            print(f"Quantization Error (QE):\t{self.QE_}")
            print(f"Topographic Error (TE): \t{self.TE_}")

        return self

    def _calc_unique_b2mu_edges_counts_distances(self, X):
        b2mu_flat_inds_ = np.argsort(self.som_._distance_from_weights(X), axis=1)[:, :2]
        b2mu_x_inds, b2mu_y_inds = np.unravel_index(b2mu_flat_inds_, self.lattice_shape_)
        b2mu_flat_inds_distance = np.linalg.norm(
          np.hstack([np.diff(b2mu_x_inds), np.diff(b2mu_y_inds)]),
          axis=1
        )

        reordered_b2mu_x_inds, reordered_b2mu_y_inds = np.unravel_index(np.sort(b2mu_flat_inds_, axis=1),
                                                                        self.lattice_shape_)
        reordered_b2mu_edges = np.column_stack([
          reordered_b2mu_x_inds[:, 0], reordered_b2mu_y_inds[:, 0],
          reordered_b2mu_x_inds[:, 1], reordered_b2mu_y_inds[:, 1]
        ])
        unique_b2mu_edges, unique_b2mu_flat_inds, unique_b2mu_counts = np.unique(reordered_b2mu_edges, axis=0, return_index=True, return_counts=True)

        return unique_b2mu_edges, unique_b2mu_counts, b2mu_flat_inds_distance[unique_b2mu_flat_inds]

    def _calc_topographic_error_hops(self):
        if np.prod(self.lattice_shape_) == 1:
            return float("nan"), float("nan")

        edges = self.unique_b2mu_edges_
        counts = self.unique_b2mu_counts_

        dx = np.abs(edges[:, 2] - edges[:, 0])
        dy = np.abs(edges[:, 3] - edges[:, 1])
        excess_hops = np.maximum(0.0, np.maximum(dx, dy) - 1.0)

        hops_sum = float(np.sum(counts * excess_hops))
        hops_max = float(np.max(excess_hops)) if len(excess_hops) > 0 else 0.0
        return hops_sum, hops_max

    def __require_fitted(self):
        assert hasattr(self, "fitted_") and self.fitted_, "This SOM representation has not been fitted yet."
