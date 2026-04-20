import torch
from settings.settings import HyperbolicPoint, TangentVector, EuclideanEmbedding, InvCurvature
from manifolds.manifold import Manifold


class Hyperboloid(Manifold):
    def __init__(self, device: torch.device):
        super().__init__()
        self.device = device
        self.name = "hyperboloid"

    def _convert_to_tangent_vector(self, u: EuclideanEmbedding) -> TangentVector:
        zeros = torch.zeros(u.shape[:-1] + (1,), dtype=torch.float).to(device=self.device)
        return torch.cat((zeros, u), dim=-1)

    def inner_prod(
            self,
            x: HyperbolicPoint | TangentVector,
            y: HyperbolicPoint | TangentVector,
            k: InvCurvature = torch.tensor([1.0], dtype=torch.float),
            keep_dim: bool = True,
    ) -> torch.Tensor:
        """
        <x, y> = -x0*y0 + x1*y1 + ... + xd*yd
        """
        inn_prod = torch.sum(x * y, dim=-1) - 2*x[..., 0]*y[..., 0]
        if keep_dim:
            return inn_prod.view(inn_prod.shape + (1, ))
        return inn_prod

    def norm(
            self,
            u: TangentVector,
            k: InvCurvature = torch.tensor([1.0], dtype=torch.float),
            keep_dim: bool = True,
    ) -> torch.Tensor:
        u_dot_u = self.inner_prod(u, u, keep_dim=keep_dim).clamp(min=self.eps[u.dtype])
        return torch.sqrt(u_dot_u)

    def hyp_dist(self, x: HyperbolicPoint, y: HyperbolicPoint, k: InvCurvature) -> torch.Tensor:
        """
        hyperbolic distance between x and y (with curvature -1/k**2)
        """
        x_dot_y = self.inner_prod(x, y, keep_dim=True)
        # Make sure that argument of acosh is bigger than 1
        return k * torch.acosh(torch.clamp(-x_dot_y / k ** 2, min=1 + self.eps[x_dot_y.dtype]))

    def project_onto_hyperboloid(self, x: HyperbolicPoint, k: InvCurvature) -> HyperbolicPoint:
        """
        Makes sure that x lies on the hyperboloid sheet with value -k**2
        With x := (x0, z), substitute x0 by sqrt(k**2 + |z|**2)
        """
        new_x0 = torch.sqrt(
            k**2 + torch.sum(x[..., 1:]**2, dim=-1, keepdim=True)
        ).clamp(min=self.eps[x.dtype], max=self.max_value)
        return torch.cat((new_x0, x[..., 1:]), dim=-1)

    def project_onto_tangent_space(self, x: HyperbolicPoint, u: TangentVector) -> TangentVector:
        """
        Makes sure that u belongs to T_xH
        With x := (x0, z) and u := (u0, v), substitutes u0 by zv / x0
        """
        new_u0 = (
                torch.sum(x[..., 1:] * u[..., 1:], dim=-1) /
                torch.clamp(x[..., 0], min=self.eps[x.dtype])
        )
        new_u0 = new_u0.view(new_u0.shape + (1, ))
        return torch.cat((new_u0, u[..., 1:]), dim=-1)

    def exp_map(self, x: HyperbolicPoint, u: TangentVector | EuclideanEmbedding, k: InvCurvature) -> HyperbolicPoint:
        """
        x: base point
        u: tangent vector
        k: inverse curvature
        """
        if u.shape[-1] < x.shape[-1]:
            u = self._convert_to_tangent_vector(u)
        u_norm = torch.clamp(self.norm(u, keep_dim=True), max=self.max_norm)
        t = torch.clamp(u_norm / (k + self.eps[u.dtype]), min=self.eps[u.dtype], max=self.max_value)
        return self.project_onto_hyperboloid(x * torch.cosh(t) + (u / t) * torch.sinh(t), k=k)

    def exp_map0(self, u: EuclideanEmbedding, k: InvCurvature) -> HyperbolicPoint:
        """
        exponential map at the origin
        u: tangent vector at T_0H
        d: dimension of Minkowski ambient space
        k: inverse curvature
        """
        u_norm = torch.clamp(torch.sqrt(u.pow(2).sum(dim=-1)), max=self.max_norm)
        u_norm = u_norm.view(u_norm.shape + (1, ))
        t = torch.clamp(u_norm / (k + self.eps[u.dtype]), min=1 + self.eps[u.dtype], max=self.max_value)
        return torch.cat((k * torch.cosh(t), (u / t) * torch.sinh(t)), dim=-1)

    def log_map(self, x: HyperbolicPoint, y: HyperbolicPoint, k: InvCurvature) -> TangentVector:
        """
        x: base point
        y: argument point

        returns u in T_xH such that exp_x(u) = y
        """
        x_dot_y_k_sq = self.inner_prod(x, y, keep_dim=True) / k**2
        n = torch.clamp(torch.sqrt(x_dot_y_k_sq**2 - 1), min=self.eps[x_dot_y_k_sq.dtype], max=self.max_value)
        u = (y + x_dot_y_k_sq * x) * torch.acosh((-x_dot_y_k_sq).clamp(min=1+self.eps[x_dot_y_k_sq.dtype])) / n
        return self.project_onto_tangent_space(x, u)

    def log_map0(self, y: HyperbolicPoint, k: InvCurvature) -> EuclideanEmbedding:
        """
        y: argument point

        returns u in T_0H such that exp_0(u) = y
        """
        x_dot_y_k_sq = - y[..., 0] / k  # <x, y> / K**2
        x_dot_y_k_sq = x_dot_y_k_sq.view(x_dot_y_k_sq.shape + (1, ))
        n = torch.clamp(torch.sqrt(x_dot_y_k_sq**2 - 1), min=self.eps[x_dot_y_k_sq.dtype], max=self.max_value)
        return y[..., 1:] * torch.acosh((-x_dot_y_k_sq).clamp(min=1+self.eps[x_dot_y_k_sq.dtype])) / n

    def parallel_transport(
            self,
            x: HyperbolicPoint,
            y: HyperbolicPoint,
            u: TangentVector,
            k: InvCurvature
    ) -> TangentVector:
        k_sq = k**2
        x_dot_y_k_sq = self.inner_prod(x, y, keep_dim=True) / k_sq
        u_dot_y = self.inner_prod(u, y, keep_dim=True)
        pt_u = u - u_dot_y * (1 + x_dot_y_k_sq) * (x + y) / ((x_dot_y_k_sq**2 - 1) * k_sq)
        return self.project_onto_tangent_space(y, pt_u)

    def parallel_transport0(
            self,
            y: HyperbolicPoint,
            u: EuclideanEmbedding,
            k: InvCurvature
    ) -> TangentVector:
        k_sq = k**2
        u = self._convert_to_tangent_vector(u)
        x_dot_y_k_sq = - y[..., 0] / k  # <x, y> / K**2
        x_dot_y_k_sq = x_dot_y_k_sq.view(x_dot_y_k_sq.shape + (1, ))
        u_dot_y = self.inner_prod(u, y, keep_dim=True)
        y_plus_x = torch.clone(y)
        y_plus_x[..., 0] += k
        pt_u = u - u_dot_y * (1 + x_dot_y_k_sq) * y_plus_x / ((x_dot_y_k_sq**2 - 1) * k_sq)
        return self.project_onto_tangent_space(y, pt_u)

    @staticmethod
    def hyp_to_poincare(x: HyperbolicPoint, k: InvCurvature) -> HyperbolicPoint:
        x0 = x[..., 0].view(x.shape[:-1] + (1, ))
        return x[..., 1:] / (k + x0)
