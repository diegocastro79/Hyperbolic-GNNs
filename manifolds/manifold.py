import torch
from settings.settings import HyperbolicPoint, TangentVector, EuclideanEmbedding, InvCurvature
from abc import ABC, abstractmethod


class Manifold(ABC):
    """
    Abstract class for defining the hyperbolic manifold
    """
    def __init__(self):
        super(Manifold, self).__init__()
        self.max_norm = 1e6
        self.min_norm = 1e-15
        self.max_value = 1e20
        self.eps = {torch.float32: 1e-7, torch.float64: 1e-15}
        self.name = ""

    @abstractmethod
    def inner_prod(
            self,
            x: HyperbolicPoint | TangentVector,
            y: HyperbolicPoint | TangentVector,
            k: InvCurvature = torch.tensor([1.0]),
            keep_dim: bool = True,
    ) -> torch.Tensor:
        raise NotImplementedError

    @abstractmethod
    def norm(
            self,
            u: TangentVector,
            k: InvCurvature = torch.tensor([1.0]),
            keep_dim: bool = True,
    ) -> torch.Tensor:
        raise NotImplementedError

    @abstractmethod
    def hyp_dist(
            self,
            x: HyperbolicPoint,
            y: HyperbolicPoint,
            k: InvCurvature,
    ) -> torch.Tensor:
        raise NotImplementedError

    @abstractmethod
    def exp_map(
            self,
            x: HyperbolicPoint,
            u: TangentVector | EuclideanEmbedding,
            k: InvCurvature,
    ) -> HyperbolicPoint:
        raise NotImplementedError

    @abstractmethod
    def log_map(
            self,
            x: HyperbolicPoint,
            y: HyperbolicPoint,
            k: InvCurvature,
    ) -> TangentVector:
        raise NotImplementedError

    @abstractmethod
    def exp_map0(
            self,
            u: EuclideanEmbedding,
            k: InvCurvature,
    ) -> HyperbolicPoint:
        raise NotImplementedError

    @abstractmethod
    def log_map0(
            self,
            y: HyperbolicPoint,
            k: InvCurvature,
    ) -> EuclideanEmbedding:
        raise NotImplementedError

    @abstractmethod
    def parallel_transport(
            self,
            x: HyperbolicPoint,
            y: HyperbolicPoint,
            u: TangentVector,
            k: InvCurvature
    ) -> TangentVector:
        raise NotImplementedError

    @abstractmethod
    def parallel_transport0(
            self,
            y: HyperbolicPoint,
            u: EuclideanEmbedding,
            k: InvCurvature
    ) -> TangentVector:
        raise NotImplementedError

