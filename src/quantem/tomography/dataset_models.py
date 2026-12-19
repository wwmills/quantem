import warnings
from abc import abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray
from torch.utils.data import Dataset

from quantem.core.datastructures.dataset3d import Dataset3d
from quantem.core.io.serialize import AutoSerialize
from quantem.core.ml.constraints import BaseConstraints, Constraints
from quantem.core.ml.optimizer_mixin import OptimizerMixin
from quantem.tomography.utils import tv_loss_1d

DEFOCUS_MODELS = ("per_image", "fixed_offsets")

# --- Constraints ---


class DatasetConstraintParams:
    """
    Namespace class for dataset constraint parameter dataclasses and parsing utilities.

    Contains constraint definitions for different tomography dataset types and a
    factory method for instantiating the appropriate constraint class from a dict.

    Supported constraint types
    --------------------------
    BaseTomographyDatasetConstraints
        Base soft constraints for z-position and lateral shift regularization.
    ThroughFocalDatasetConstraints
        Inherits base constraints; not yet implemented.

    Examples
    --------
    >>> DatasetConstraintParams.parse_dict({"name": "base_tomography_dataset", "tv_zs": 0.1})
    BaseTomographyDatasetConstraints(tv_zs=0.1, tv_shifts=0.0)
    >>> DatasetConstraintParams.parse_dict({"type": "base_tomography_dataset"})
    BaseTomographyDatasetConstraints(tv_zs=0.0, tv_shifts=0.0)
    """

    @dataclass
    class BaseTomographyDatasetConstraints(Constraints):
        """
        Soft constraints for a base tomography dataset.

        Attributes
        ----------
        tv_zs : float
            Total variation regularization weight for Z1 and Z3 Euler angles.
        tv_shifts : float
            Total variation regularization weight for X and Y shifts.
        soft_constraint_keys : list[str]
            Constraint fields penalized softly during optimization.
        hard_constraint_keys : list[str]
            Constraint fields enforced strictly (none for this class).
        """

        tv_zs: float = 0.0
        tv_shifts: float = 0.0
        _name: str = "base_tomography_dataset"

        soft_constraint_keys = ["tv_zs", "tv_shifts"]
        hard_constraint_keys = []

    @dataclass
    class ThroughFocalDatasetConstraints(BaseTomographyDatasetConstraints):
        """
        Constraints for a through-focal tomography dataset.

        Inherits all constraints from ``BaseTomographyDatasetConstraints``.
        Currently not implemented — instantiation will raise ``NotImplementedError``.
        """

        pass

    @classmethod
    def parse_dict(
        cls, d: dict
    ) -> "DatasetConstraintParams.BaseTomographyDatasetConstraints | DatasetConstraintParams.ThroughFocalDatasetConstraints":
        """
        Instantiate a dataset constraint dataclass from a configuration dictionary.

        The dictionary must contain a ``'name'`` or ``'type'`` key identifying
        which constraint class to construct. All remaining keys are forwarded as
        keyword arguments to the selected dataclass.

        Parameters
        ----------
        d : dict
            Configuration dictionary. Must include ``'name'`` or ``'type'``
            with one of the following values (case-insensitive):

            - ``'base_tomography_dataset'`` → :class:`BaseTomographyDatasetConstraints`
            - ``'through_focal_dataset'`` → :class:`ThroughFocalDatasetConstraints`
              *(not yet implemented)*

            The value may also be a class ``type`` object, in which case its
            ``__name__`` is used after lower-casing.

        Returns
        -------
        BaseTomographyDatasetConstraints or ThroughFocalDatasetConstraints
            An instance of the appropriate constraint dataclass.

        Raises
        ------
        ValueError
            If neither ``'name'`` nor ``'type'`` is present, if the value is not
            a string or type, or if the name does not match any known dataset
            constraint type.
        NotImplementedError
            If ``'through_focal_dataset'`` is requested, as it is not yet implemented.
        """
        d = dict(d)
        name = d.pop("name", None)
        type_ = d.pop("type", None)
        name = name or type_
        if name is None:
            raise ValueError("Must provide either 'name' or 'type' key")
        if isinstance(name, type):
            name = name.__name__.lower()
        elif isinstance(name, str):
            name = name.lower()
        else:
            raise ValueError(f"Unknown dataset constraint type: {name}")
        if name == "base_tomography_dataset":
            return DatasetConstraintParams.BaseTomographyDatasetConstraints(**d)
        elif name == "through_focal_dataset":
            raise NotImplementedError("Through focal dataset constraints are not implemented yet.")
        else:
            raise ValueError(f"Unknown dataset constraint type: {name.lower()}")


DatasetConstraintsType = (
    DatasetConstraintParams.BaseTomographyDatasetConstraints
    | DatasetConstraintParams.ThroughFocalDatasetConstraints
)


@dataclass
class DatasetValue:
    """
    Class for storing the forward call for both PixDataset and INRDataset.
    """

    target: torch.Tensor
    tilt_angle: int | float
    pixel_loc: tuple[int, int] | None = None  # Only for INRDataset
    projection_idx: int | None = None  # Only for INRDataset
    pose: tuple[torch.nn.Parameter, torch.nn.Parameter, torch.nn.Parameter] | None = (
        None  # If there is pose optimization.  # Pose is tuple (shifts, z1, z3)
    )


class TomographyDatasetBase(AutoSerialize, OptimizerMixin, nn.Module):
    """
    Base tomography dataset class for all tomography datasets to inherit from.
    """

    _token = object()

    DEFAULT_LRS = {
        "pose": 5e-2,
    }

    def __init__(
        self,
        tilt_stack: Dataset3d | NDArray | torch.Tensor,
        tilt_angles: NDArray | torch.Tensor,
        learn_shift: bool = True,
        learn_tilt_axis: bool = True,
        norm_quantile: bool = True,
        _token: object | None = None,
    ):
        AutoSerialize.__init__(self)
        OptimizerMixin.__init__(self)
        nn.Module.__init__(self)
        if _token is not self._token:
            raise RuntimeError("Use TomographyPixDataset.from_* to instantiate this class.")

        if not (
            tilt_stack.shape[0] == tilt_angles.shape[0]
        ):
            raise ValueError(
                "The number of tilt projections should be in the first dimension of the dataset."
            )

        if type(tilt_stack) is not torch.Tensor:
            tilt_stack = torch.from_numpy(tilt_stack)
        if type(tilt_angles) is not torch.Tensor:
            tilt_angles = torch.from_numpy(tilt_angles)
        if norm_quantile:
            max_val = torch.quantile(tilt_stack, 0.95)
        else:
            max_val = torch.max(tilt_stack)

        # Tilt stack normalization
        tilt_stack = tilt_stack / max_val

        self.tilt_stack = tilt_stack
        self.tilt_angles = tilt_angles
        self.learn_shift = learn_shift
        self.learn_tilt_axis = learn_tilt_axis

        # The reference tilt angle is the one with the smallest absolute tilt angle.
        # I.e, the pose will not be optimized for the reference tilt angle.
        self._reference_tilt_angle_idx = torch.argmin(torch.abs(self.tilt_angles))
        # TODO: Implement AuxParams from old tomography_dataset.py here.

        # TODO: The parameters won't be initialized unless .to(device) is called.
        self._z1_angles = torch.zeros(self.learnable_tilts)
        self._z3_angles = torch.zeros(self.learnable_tilts)
        self._shifts = torch.zeros(self.learnable_tilts, 2)

        # Fixed zeros for reference tilt
        self._z1_ref = torch.zeros(1)
        self._z3_ref = torch.zeros(1)
        self._shifts_ref = torch.zeros(1, 2)

    # --- Class methods ---
    @classmethod
    def from_data(
        cls,
        tilt_stack: Dataset3d | NDArray | torch.Tensor,
        tilt_angles: NDArray | torch.Tensor,
        learn_shift: bool = True,
        learn_tilt_axis: bool = True,
        norm_quantile: bool = True,
    ):
        return cls(
            tilt_stack=tilt_stack,
            tilt_angles=tilt_angles,
            learn_shift=learn_shift,
            learn_tilt_axis=learn_tilt_axis,
            norm_quantile=norm_quantile,
            _token=cls._token,
        )

    # --- Optimization Parameters ---

    def get_optimization_parameters(self) -> dict[str, list[torch.Tensor]]:
        """Single param group keyed by DEFAULT_OPTIMIZER_KEY.

        Hyperparameters are baked by ``set_optimizer``, not here — return only the tensors,
        matching the ``dict[str, list[tensor]]`` contract the object models use.
        """
        return {self.DEFAULT_OPTIMIZER_KEY: list(self.parameters())}

    # --- Forward pass ---
    @abstractmethod
    def forward(
        self,
        dummy_input: Any = None,  # Note all nn.Modules require some input.
    ):
        """
        Forward pass should be implemented in subclasses.
        """
        raise NotImplementedError("This method should be implemented in subclasses.")

    # --- Properties ---
    @property
    def tilt_stack(self) -> torch.Tensor:
        return self._tilt_stack

    @tilt_stack.setter
    def tilt_stack(self, tilt_stack: torch.Tensor):
        if type(tilt_stack) is not torch.Tensor:
            print("Converting tilt stack to torch.Tensor")
            tilt_stack = torch.from_numpy(tilt_stack)

        self._tilt_stack = tilt_stack

    @property
    def tilt_angles(self) -> torch.Tensor:
        return self._tilt_angles

    @tilt_angles.setter
    def tilt_angles(self, tilt_angles: torch.Tensor):
        if type(tilt_angles) is not torch.Tensor:
            print("Converting tilt angles to torch.Tensor")
            tilt_angles = torch.from_numpy(tilt_angles)

        self._tilt_angles = tilt_angles

    @property
    def learn_shift(self) -> bool:
        return self._learn_shift

    @learn_shift.setter
    def learn_shift(self, learn_shift: bool):
        self._learn_shift = learn_shift

    @property
    def learn_tilt_axis(self) -> bool:
        return self._learn_tilt_axis

    @learn_tilt_axis.setter
    def learn_tilt_axis(self, learn_tilt_axis: bool):
        self._learn_tilt_axis = learn_tilt_axis

    @property
    def reference_tilt_idx(self) -> int:
        return int(self._reference_tilt_angle_idx)

    @reference_tilt_idx.setter
    def reference_tilt_idx(self, reference_tilt_idx: int):
        self._reference_tilt_angle_idx = reference_tilt_idx

    @property
    def learnable_tilts(self) -> int:
        return self.tilt_angles.shape[0] - 1

    @learnable_tilts.setter
    def learnable_tilts(self, learnable_tilts: int):
        self._learnable_tilts = learnable_tilts

    @property
    def z1_params(self) -> torch.nn.Parameter:
        return self._z1_params

    @z1_params.setter
    def z1_params(self, z1_angles: torch.Tensor, device: str):
        self._z1_params = nn.Parameter(z1_angles.to(device))

    @property
    def z3_params(self) -> torch.nn.Parameter:
        return self._z3_params

    @z3_params.setter
    def z3_params(self, z3_angles: torch.Tensor, device: str):
        self._z3_params = nn.Parameter(z3_angles.to(device))

    @property
    def shifts_params(self) -> torch.nn.Parameter:
        return self._shifts_params

    @shifts_params.setter
    def shifts_params(self, shifts: torch.Tensor, device: str):
        self._shifts_params = nn.Parameter(shifts.to(device))

    @property
    def device(self) -> torch.device:
        return self._device

    @device.setter
    def device(self, device: torch.device | str):
        if isinstance(device, str):
            device = torch.device(device)
        self._device = device

    # --- Helper Functions ---
    @abstractmethod
    def to(self, device: torch.device | str):  # type: ignore
        """
        Moves the dataset to the device, and also insantiates the aux params to the device.
        """

        raise NotImplementedError("This method should be implemented in subclasses.")

    def _pose_to(self, device: torch.device | str):
        """Move the pose parameters to `device`, creating them on the first call.

        Later calls move them in place, so they keep their learned values and
        the optimizer keeps its state for them.
        """
        if "_z1_params" not in self._parameters:
            self._z1_params = nn.Parameter(self._z1_angles)
            self._z3_params = nn.Parameter(self._z3_angles)
            self._shifts_params = nn.Parameter(self._shifts)
        for param in (self._z1_params, self._z3_params, self._shifts_params):
            param.data = param.data.to(device)
        self._z1_ref = self._z1_ref.to(device)
        self._z3_ref = self._z3_ref.to(device)
        self._shifts_ref = self._shifts_ref.to(device)


class TomographyDatasetConstraints(BaseConstraints, TomographyDatasetBase):
    DEFAULT_CONSTRAINTS = DatasetConstraintParams.BaseTomographyDatasetConstraints()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.constraints: DatasetConstraintParams.BaseTomographyDatasetConstraints = (
            self.DEFAULT_CONSTRAINTS.copy()
        )

    def apply_soft_constraints(self) -> torch.Tensor:
        soft_loss = torch.tensor(0.0, device=self.z1_params.device)
        if self.constraints.tv_zs > 0:
            tv_loss_zs = tv_loss_1d(self.z1_params)
            tv_loss_zs += tv_loss_1d(self.z3_params)
            tv_loss_zs = self.constraints.tv_zs * tv_loss_zs
            soft_loss += tv_loss_zs

        if self.constraints.tv_shifts > 0:
            # Shift params is of shape (N, 2)
            tv_loss_shifts = tv_loss_1d(self.shifts_params[:, 0])
            tv_loss_shifts += tv_loss_1d(self.shifts_params[:, 1])
            tv_loss_shifts = self.constraints.tv_shifts * tv_loss_shifts
            soft_loss += tv_loss_shifts
        return soft_loss

    def apply_hard_constraints(self) -> torch.Tensor:
        """
        No hard constraints have been implemented yet.
        """
        return torch.tensor(0.0)


class TomographyPixDataset(TomographyDatasetConstraints):
    """
    Dataset class for pixel-based tomography, i.e AD, SIRT, WBP, etc...

    These algorithms only require the tilt image in the forward call.
    """

    def __init__(
        self,
        tilt_stack: Dataset3d | NDArray | torch.Tensor,
        tilt_angles: NDArray | torch.Tensor,
        learn_shift: bool = True,
        learn_tilt_axis: bool = True,
        norm_quantile: bool = True,
        _token: object | None = None,
    ):
        super().__init__(
            tilt_stack=tilt_stack,
            tilt_angles=tilt_angles,
            learn_shift=learn_shift,
            learn_tilt_axis=learn_tilt_axis,
            norm_quantile=norm_quantile,
            _token=_token,
        )

    def forward(  # type:ignore
        self,
        proj_idx: int,
    ) -> DatasetValue:
        """
        Forward pass for pixel-based tomography.
        Returns the full tilt image for the given projection index, and the tilt angle.
        """

        return DatasetValue(
            target=self.tilt_stack[proj_idx],
            tilt_angle=self.tilt_angles[proj_idx].item(),
            pixel_loc=None,
        )

    def to(self, device: str | torch.device):
        """
        Moves the tilt stack and tilt_angles to the device, along with other nn.Parameters to the device.
        """
        self.tilt_stack = self.tilt_stack.to(device)
        self.tilt_angles = self.tilt_angles.to(device)
        self._pose_to(device)
        self.device = device


class TomographyINRDataset(TomographyDatasetConstraints, Dataset):
    """
    Dataset class for INR-based tomography.

    The two main methods here are that the `forward` call will return the relative pose parameters,
    while `__getitem__` will actually return the pixel values of the tilt stack.

    TODO: I think TomographyINRDataset shouldn't handle the train/val split and will be handled later? Yea this is handled in setup_dataloader in DDP
    """

    def __init__(
        self,
        tilt_stack: Dataset3d | NDArray | torch.Tensor,
        tilt_angles: NDArray | torch.Tensor,
        learn_shift: bool = True,
        learn_tilt_axis: bool = True,
        norm_quantile: bool = True,
        seed: int = 42,
        _token: object | None = None,
    ):
        super().__init__(
            tilt_stack,
            tilt_angles,
            learn_shift,
            learn_tilt_axis,
            norm_quantile,
            _token=_token,
        )

    # --- Forward Pass w/ Params Method for OptimizerMixin ---
    def forward(self, dummy_input: Any = None):
        """
        Forward pass for INR-based tomography. In the forward pass, the only parameters that
        are passed will be the shifts, z1 and z3 Euler angles.
        """

        first_half_shifts = self.shifts_params[: self.reference_tilt_idx]
        second_half_shifts = self.shifts_params[self.reference_tilt_idx :]
        shifts = torch.cat([first_half_shifts, self._shifts_ref, second_half_shifts], dim=0)

        first_half_z1 = self.z1_params[: self.reference_tilt_idx]
        second_half_z1 = self.z1_params[self.reference_tilt_idx :]
        z1 = torch.cat([first_half_z1, self._z1_ref, second_half_z1], dim=0)

        first_half_z3 = self.z3_params[: self.reference_tilt_idx]
        second_half_z3 = self.z3_params[self.reference_tilt_idx :]
        z3 = torch.cat([first_half_z3, self._z3_ref, second_half_z3], dim=0)

        if self.learn_shift and self.learn_tilt_axis:
            return shifts, z1, z3
        elif self.learn_shift:
            return shifts, torch.zeros_like(z1), torch.zeros_like(z3)
        elif self.learn_tilt_axis:
            return torch.zeros_like(shifts), z1, z3
        else:
            return torch.zeros_like(shifts), torch.zeros_like(z1), torch.zeros_like(z3)

    def get_coords(
        self, batch: dict[str, torch.Tensor], N: int, num_samples_per_ray: int
    ) -> torch.Tensor:
        with torch.autocast(device_type=self.device.type, enabled=False):
            pixel_i = batch["pixel_i"].to(
                self.device, dtype=torch.float32, non_blocking=True
            )
            pixel_j = batch["pixel_j"].to(
                self.device, dtype=torch.float32, non_blocking=True
            )
            phis = batch["phi"].to(self.device, dtype=torch.float32, non_blocking=True)
            projection_indices = batch["projection_idx"].to(self.device, non_blocking=True)
            Nx_img = self.tilt_stack.shape[2]
            Ny_img = self.tilt_stack.shape[1]
            with torch.no_grad():
                batch_ray_coords = self.create_batch_rays(
                    pixel_i, pixel_j, N, num_samples_per_ray, Nx=Nx_img, Ny=Ny_img
                )

            shifts, z1_params, z3_params = self.forward(None)
            batch_shifts = torch.index_select(shifts.float(), 0, projection_indices)
            batch_z1 = torch.index_select(z1_params.float(), 0, projection_indices)
            batch_z3 = torch.index_select(z3_params.float(), 0, projection_indices)

            transformed_rays = self.transform_batch_rays(
                batch_ray_coords,
                z1=batch_z1,
                x=phis,
                z3=batch_z3,
                shifts=batch_shifts,
                N=N,
                sampling_rate=1.0,
                Nx=Nx_img,
                Ny=Ny_img,
            )
            return transformed_rays.reshape(-1, 3)

    @staticmethod
    def create_batch_rays(
        pixel_i: torch.Tensor,
        pixel_j: torch.Tensor,
        N: int,
        num_samples_per_ray: int,
        Nx: int | None = None,
        Ny: int | None = None,
    ) -> torch.Tensor:
        # Lateral positions are normalized by the image's own size; N only sets depth.
        Nx = N if Nx is None else Nx
        Ny = N if Ny is None else Ny
        batch_size = len(pixel_i)
        x_coords = (pixel_j / (Nx - 1)) * 2 - 1
        y_coords = (pixel_i / (Ny - 1)) * 2 - 1
        z_coords = torch.linspace(
            -1, 1, num_samples_per_ray, device=pixel_i.device, dtype=torch.float32
        )

        rays = torch.zeros(
            batch_size,
            num_samples_per_ray,
            3,
            device=pixel_i.device,
            dtype=torch.float32,
        )

        rays[:, :, 0] = x_coords.unsqueeze(1)
        rays[:, :, 1] = y_coords.unsqueeze(1)
        rays[:, :, 2] = z_coords.unsqueeze(0)

        return rays

    @staticmethod
    def transform_batch_rays(
        rays: torch.Tensor,
        z1: torch.Tensor,
        x: torch.Tensor,
        z3: torch.Tensor,
        shifts: torch.Tensor,
        N: int,
        sampling_rate: float,
        Nx: int | None = None,
        Ny: int | None = None,
    ) -> torch.Tensor:
        Nx = N if Nx is None else Nx
        Ny = N if Ny is None else Ny
        shift_x_norm = (shifts[:, 0:1] * sampling_rate * 2) / (Nx - 1)
        shift_y_norm = (shifts[:, 1:2] * sampling_rate * 2) / (Ny - 1)

        rays_x = rays[:, :, 0] - shift_x_norm
        rays_y = rays[:, :, 1] - shift_y_norm
        rays_z = rays[:, :, 2]

        theta = torch.deg2rad(-z3).view(-1, 1)
        cos_t = torch.cos(theta)
        sin_t = torch.sin(theta)

        rays_x_rot1 = cos_t * rays_x - sin_t * rays_y
        rays_y_rot1 = sin_t * rays_x + cos_t * rays_y
        rays_z_rot1 = rays_z

        theta = torch.deg2rad(x).view(-1, 1)
        cos_t = torch.cos(theta)
        sin_t = torch.sin(theta)

        rays_x_rot2 = rays_x_rot1
        rays_y_rot2 = cos_t * rays_y_rot1 - sin_t * rays_z_rot1
        rays_z_rot2 = sin_t * rays_y_rot1 + cos_t * rays_z_rot1

        theta = torch.deg2rad(-z1).view(-1, 1)
        cos_t = torch.cos(theta)
        sin_t = torch.sin(theta)

        rays_x_final = cos_t * rays_x_rot2 - sin_t * rays_y_rot2
        rays_y_final = sin_t * rays_x_rot2 + cos_t * rays_y_rot2
        rays_z_final = rays_z_rot2

        transformed_rays = torch.stack([rays_x_final, rays_y_final, rays_z_final], dim=2)

        return transformed_rays

    @staticmethod
    def integrate_rays(
        rays: torch.Tensor, num_samples_per_ray: int, target_values_len: int
    ) -> torch.Tensor:
        ray_densities = rays.view(
            target_values_len,
            num_samples_per_ray,
        )
        step_size = 2.0 / (num_samples_per_ray - 1)

        predicted_values = ray_densities.sum(dim=1) * step_size

        return predicted_values

    # --- Torch Dataset Methods ---
    def __getitem__(
        self,
        idx: int,
    ) -> dict:
        """
        Gets the item for INR i.e, the project index, pixel value at (i, j), and the tilt angle.
        """

        actual_idx = idx

        projection_idx = actual_idx // (self.tilt_stack.shape[1] * self.tilt_stack.shape[2])
        remaining = actual_idx % (self.tilt_stack.shape[1] * self.tilt_stack.shape[2])

        pixel_i = remaining // self.tilt_stack.shape[2]
        pixel_j = remaining % self.tilt_stack.shape[2]

        return {
            "projection_idx": torch.tensor(projection_idx),
            "pixel_i": torch.tensor(pixel_i),
            "pixel_j": torch.tensor(pixel_j),
            "phi": self.tilt_angles[projection_idx],  # tensor
            "target_value": self.tilt_stack[projection_idx, pixel_i, pixel_j],  # tensor
        }

    def __len__(
        self,
    ):
        """
        Returns the number of pixels in the tilt stack.
        """
        return self.tilt_stack.shape[0] * self.tilt_stack.shape[1] * self.tilt_stack.shape[2]

    def to(self, device: torch.device | str):
        self._pose_to(device)
        self.device = device
        self.reconnect_optimizer_to_parameters()

    # --- Save learned parameters ---

    def save_parameters(self, path: str):
        """
        Saves the learned parameters to a file.
        """
        torch.save(
            {
                "z1": self._z1_params.detach().cpu(),
                "z3": self._z3_params.detach().cpu(),
                "shifts": self._shifts_params.detach().cpu(),
            },
            path,
        )

    def load_parameters(self, path: str):
        """
        Loads the learned parameters from a file.
        """
        data = torch.load(path)
        self._z1_params = nn.Parameter(data["z1"]).to(self.device)
        self._z3_params = nn.Parameter(data["z3"]).to(self.device)
        self._shifts_params = nn.Parameter(data["shifts"]).to(self.device)
        if self.optimizer is not None:
            self.reconnect_optimizer_to_parameters()


class TomographyINRPretrainDataset(Dataset):
    """
    Dataset class for pretraining INR models.

    `pretrain_target` must be in the reconstruction (`obj_view`, SIRT / FBP) layout
    [C, X, Z, Y]. A [C, Z, Y, X] volume, such as a phantom, is misoriented unless it is
    permuted first, ``vol.permute(0, 3, 1, 2)``.
    """

    def __init__(
        self,
        pretrain_target: torch.Tensor,
    ):
        data = pretrain_target.float()

        total_elements = data.numel()
        if total_elements > 1e6:
            sample_size = min(int(1e6), total_elements)
            flat_data = data.flatten()
            indices = torch.randperm(total_elements)[:sample_size]
            sampled_data = flat_data[indices]
            data_quantile = torch.quantile(sampled_data, 0.95)
        else:
            data_quantile = torch.quantile(data, 0.95)

        data = data / data_quantile
        # pretrain_target is in the obj_view layout [C, X, Z, Y]; the coordinates are (x, y, z).
        data = torch.permute(data, (0, 1, 3, 2))

        self.volume = data.cpu()
        self.N = pretrain_target.shape[1]  # Assumes cubic volume.
        self.total_samples = pretrain_target.shape[1] ** 3

        coords_1d = torch.linspace(-1, 1, self.N)
        x, y, z = torch.meshgrid(coords_1d, coords_1d, coords_1d, indexing="ij")
        self.coords = torch.stack([x, y, z], dim=-1).reshape(-1, 3).cpu()
        # (N^3,) for one channel, (N^3, C) otherwise
        self.targets = self.volume.reshape(self.volume.shape[0], -1).T.squeeze(-1).cpu()

    def __len__(self):
        return self.total_samples

    def __getitem__(self, idx):
        return {"coords": self.coords[idx], "target": self.targets[idx]}


def clever_k_positions(num_rays: int, k_max: float, rays_per_ring: int = 6) -> np.ndarray:
    """
    k-space positions (1/A) of a center ray plus rings of 6, 12, ... rays inside the
    aperture k_max. Ring radii balance the aperture area per ray, and each ring is rotated
    to maximize its spacing from the rays inside it. Rings are kept whole, so the count is
    rounded up to 1, 7, 19, 37, ...
    """
    if num_rays <= 1:
        return np.zeros((1, 2))
    a = b = rays_per_ring / 2
    num_rings = max(1, int(np.ceil((-b + np.sqrt(b**2 - 4 * a * (1 - num_rays))) / (2 * a))))
    total = 1 + rays_per_ring * num_rings * (num_rings + 1) / 2
    first = k_max * 2 * np.sqrt(np.pi / (total * rays_per_ring * np.tan(np.pi / rays_per_ring)))
    ring_idx = np.arange(1, num_rings + 1)
    if num_rings < 2:
        radii = k_max * 2 * (ring_idx / (2 * num_rings + 1)) + (
            first - k_max * 2 / (2 * num_rings + 1)
        )
    else:
        outer = k_max * np.sqrt(1.0 - (num_rings * rays_per_ring) / total)
        slope = (outer - first) / (num_rings - 1.5)
        radii = slope * ring_idx + (first - slope)

    k = np.zeros((1, 2))
    for ring, radius in enumerate(radii):
        n = (ring + 1) * rays_per_ring
        phi = 2 * np.pi / n
        dphi = _max_spacing_offset(radius, n, k) if len(k) > 1 else 0.0
        angles = phi * np.arange(n) + dphi
        k = np.vstack([k, np.column_stack((radius * np.cos(angles), radius * np.sin(angles)))])
    return k


def _max_spacing_offset(radius: float, n: int, existing_k: np.ndarray, samples: int = 720):
    """Rotation of a ring of n rays that maximizes the smallest distance to existing_k."""
    phi = 2 * np.pi / n
    best, best_min, best_mean = 0.0, -np.inf, -np.inf
    for dphi in np.linspace(0.0, phi, samples, endpoint=False):
        angles = phi * np.arange(n) + dphi
        ring = np.column_stack((radius * np.cos(angles), radius * np.sin(angles)))
        nearest = np.min(np.sum((ring[:, None] - existing_k[None]) ** 2, axis=2), axis=1)
        min_d, mean_d = np.min(nearest), np.mean(nearest)
        if min_d > best_min or (np.isclose(min_d, best_min) and mean_d > best_mean):
            best, best_min, best_mean = dphi, min_d, mean_d
    return best


class TomographyFocalINRDataset(TomographyINRDataset):
    """
    Dataset class for INR-based tomography of focal series taken with a convergent probe.
    Inherits from TomographyINRDataset.

    Each pixel is modeled by num_rays straight sub-rays that cross at the focus of its
    projection. Each sub-ray is clipped to the [-1, 1]^3 box and sampled every ray_ds, and
    the pixel value is the mean of the sub-ray line integrals.

    Focus values are in normalized units: 1 is half the extent of the volume along z.
    defocus_model="per_image" gives every projection its own focus. "fixed_offsets" groups
    the projections into focal series (one per tilt angle, or focal_groups) and uses
        z_focus = base[group] + scale * offset
    where offset is each image's defocus_init minus its series mean and stays fixed.
    learn_defocus learns the focus (per image, or base per series) and learn_defocus_scale
    learns the single scale shared by all series. learn_convergence learns the convergence
    semi-angle, which scales the ray cone.
    """

    def __init__(
        self,
        tilt_stack: Dataset3d | NDArray | torch.Tensor,
        tilt_angles: NDArray | torch.Tensor,
        convergence_angle: float,
        num_rays: int = 7,
        wavelength_ang: float = 0.0197,
        voxel_size_ang: float = 1.0,
        ray_ds: float | None = None,
        stig_2: tuple[float, float] = (0.0, 0.0),
        defocus_init: NDArray | torch.Tensor | None = None,
        defocus_model: str = "per_image",
        focal_groups: NDArray | torch.Tensor | None = None,
        learn_shift: bool = False,
        learn_tilt_axis: bool = False,
        learn_defocus: bool = False,
        learn_defocus_scale: bool = False,
        learn_astigmatism: bool = False,
        learn_convergence: bool = False,
        norm_quantile: bool = False,
        _token: object | None = None,
    ):
        if defocus_model not in DEFOCUS_MODELS:
            raise ValueError(
                f"defocus_model must be one of {DEFOCUS_MODELS}, got {defocus_model!r}"
            )
        if defocus_model == "fixed_offsets" and defocus_init is None:
            raise ValueError("defocus_model='fixed_offsets' needs defocus_init")
        if learn_defocus_scale and defocus_model != "fixed_offsets":
            raise ValueError("learn_defocus_scale needs defocus_model='fixed_offsets'")
        super().__init__(
            tilt_stack,
            tilt_angles,
            learn_shift,
            learn_tilt_axis,
            norm_quantile=norm_quantile,
            _token=_token,
        )
        self.wavelength_ang = float(wavelength_ang)
        self.voxel_size_ang = float(voxel_size_ang)
        self.ray_ds = ray_ds
        self.defocus_model = defocus_model
        self.learn_defocus = learn_defocus
        self.learn_defocus_scale = learn_defocus_scale
        self.learn_astigmatism = learn_astigmatism
        self.learn_convergence = learn_convergence
        self._ray_meta: dict[str, torch.Tensor] | None = None

        k = clever_k_positions(num_rays, float(convergence_angle) / self.wavelength_ang)
        if len(k) != num_rays:
            warnings.warn(f"num_rays={num_rays} rounded up to {len(k)} to keep rings whole")
        self.num_rays = len(k)
        self.register_buffer("_k_positions", torch.from_numpy(k).float())

        n_proj = self.tilt_angles.shape[0]
        if defocus_init is None:
            z_focus = torch.zeros(n_proj)
        else:
            z_focus = torch.as_tensor(defocus_init, dtype=torch.float32).reshape(-1).clone()
            if z_focus.shape[0] != n_proj:
                raise ValueError(
                    f"defocus_init has {z_focus.shape[0]} values for {n_proj} projections"
                )
        if defocus_model == "per_image":
            self._register("_z_focus_params", z_focus, learn_defocus)
        else:
            self._init_fixed_offsets(z_focus, focal_groups)
        self._register(
            "_stig_2_params", torch.tensor(stig_2, dtype=torch.float32), learn_astigmatism
        )
        # The k-positions are built for the initial angle; the learned one rescales them.
        alpha = torch.tensor([convergence_angle], dtype=torch.float32)
        self.register_buffer("_convergence_init", alpha.clone())
        self._register("_convergence_params", alpha, learn_convergence)

    @classmethod
    def from_data(cls, tilt_stack, tilt_angles, convergence_angle: float, **kwargs):
        return cls(tilt_stack, tilt_angles, convergence_angle, _token=cls._token, **kwargs)

    def _register(self, name: str, value: torch.Tensor, learn: bool) -> None:
        if learn:
            setattr(self, name, nn.Parameter(value))
        else:
            self.register_buffer(name, value)

    def _init_fixed_offsets(self, z_focus: torch.Tensor, focal_groups) -> None:
        if focal_groups is None:
            key = torch.round(torch.as_tensor(self.tilt_angles, dtype=torch.float64) * 1e4)
        else:
            key = torch.as_tensor(focal_groups).reshape(-1)
            if key.shape[0] != z_focus.shape[0]:
                raise ValueError(
                    f"focal_groups has {key.shape[0]} values for {z_focus.shape[0]} projections"
                )
        _, group = torch.unique(key.cpu(), return_inverse=True)
        n_groups = int(group.max()) + 1
        counts = torch.bincount(group, minlength=n_groups).to(torch.float32)
        base = torch.zeros(n_groups).index_add_(0, group, z_focus) / counts
        self.register_buffer("_defocus_group", group.to(torch.long))
        self.register_buffer("_defocus_offset", z_focus - base[group])
        self._register("_defocus_base_params", base, self.learn_defocus)
        self._register("_defocus_scale_params", torch.ones(1), self.learn_defocus_scale)

    # --- Properties ---
    @property
    def _focus_param(self) -> torch.Tensor:
        """The focus tensor learn_defocus applies to: per image, or per series base."""
        if self.defocus_model == "per_image":
            return self._z_focus_params
        return self._defocus_base_params

    @property
    def z_focus_params(self) -> torch.Tensor:
        """Focus of every projection, carrying gradients only for the learned parts."""
        focus = self._focus_param if self.learn_defocus else self._focus_param.detach()
        if self.defocus_model == "per_image":
            return focus
        scale = self._defocus_scale_params
        scale = scale if self.learn_defocus_scale else scale.detach()
        return focus[self._defocus_group] + scale * self._defocus_offset

    @property
    def defocus_base(self) -> torch.Tensor:
        return self._defocus_base_params

    @property
    def defocus_scale(self) -> torch.Tensor:
        return self._defocus_scale_params

    @property
    def convergence_angle(self) -> float:
        return self._convergence_params.item()

    @property
    def stig_2_params(self) -> torch.Tensor:
        return self._stig_2_params if self.learn_astigmatism else self._stig_2_params.detach()

    def learned_defocus_tensors(self) -> list[torch.Tensor]:
        tensors = [self._focus_param] if self.learn_defocus else []
        if self.learn_defocus_scale:
            tensors.append(self._defocus_scale_params)
        return tensors

    @torch.no_grad()
    def clamp_defocus_(self, limit: float = 2.0) -> None:
        """Keep learned focus values inside [-limit, limit]."""
        if self.learn_defocus:
            self._focus_param.clamp_(-limit, limit)

    def get_optimization_parameters(self) -> dict[str, list[torch.Tensor]]:
        params = {}
        pose = []
        if self.learn_shift:
            pose.append(self.shifts_params)
        if self.learn_tilt_axis:
            pose += [self.z1_params, self.z3_params]
        if pose:
            params["pose"] = pose
        if self.learn_defocus:
            params["defocus"] = [self._focus_param]
        if self.learn_defocus_scale:
            params["defocus_scale"] = [self._defocus_scale_params]
        if self.learn_astigmatism:
            params["astigmatism"] = [self._stig_2_params]
        if self.learn_convergence:
            params["convergence"] = [self._convergence_params]
        return params

    def _normalize_optimizer_params(self, params):
        """A single optimizer spec applies to every learned group."""
        params = super()._normalize_optimizer_params(params)
        if set(params) == {self.DEFAULT_OPTIMIZER_KEY}:
            spec = params[self.DEFAULT_OPTIMIZER_KEY]
            return {key: spec for key in self.get_optimization_parameters()}
        return params

    # --- Rays ---
    def forward(self, dummy_input: Any = None):
        shifts, z1, z3 = super().forward(dummy_input)
        return shifts, z1, z3, self.z_focus_params, self.stig_2_params

    def get_coords(
        self, batch: dict[str, torch.Tensor], N: int, num_samples_per_ray: int
    ) -> torch.Tensor:
        with torch.autocast(device_type=torch.device(self.device).type, enabled=False):
            pixel_i = batch["pixel_i"].to(self.device, dtype=torch.float32, non_blocking=True)
            pixel_j = batch["pixel_j"].to(self.device, dtype=torch.float32, non_blocking=True)
            phis = batch["phi"].to(self.device, dtype=torch.float32, non_blocking=True)
            projection_indices = batch["projection_idx"].to(self.device, non_blocking=True)
            shifts, z1, z3, z_focus, stig_2 = self.forward(None)
            Nx, Ny = self.tilt_stack.shape[2], self.tilt_stack.shape[1]

            # Sub-rays are straight, so each is set by its points at z = -1 and z = +1.
            ends = self.create_ray_ends(
                pixel_i, pixel_j, N, z_focus[projection_indices].float(), stig_2.float()
            )
            ends = self.transform_batch_rays(
                ends,
                z1=z1.float()[projection_indices],
                x=phis,
                z3=z3.float()[projection_indices],
                shifts=shifts.float()[projection_indices],
                N=N,
                sampling_rate=1.0,
                Nx=Nx,
                Ny=Ny,
            ).view(len(pixel_i), 2, self.num_rays, 3)
            ds = self.ray_ds if self.ray_ds is not None else 2.0 / (num_samples_per_ray - 1)
            return self.sample_rays_in_box(
                ends[:, 0].reshape(-1, 3), ends[:, 1].reshape(-1, 3), ds
            )

    def create_ray_ends(
        self,
        pixel_i: torch.Tensor,
        pixel_j: torch.Tensor,
        N: int,
        z_focus: torch.Tensor,
        stig_2: torch.Tensor,
    ) -> torch.Tensor:
        """Sub-ray points at z = -1 and +1 before the pose transform, (batch, 2 * num_rays, 3)."""
        Nx, Ny = self.tilt_stack.shape[2], self.tilt_stack.shape[1]
        batch_size = len(pixel_i)
        x0 = (pixel_j / (Nx - 1)) * 2 - 1
        y0 = (pixel_i / (Ny - 1)) * 2 - 1
        z = torch.linspace(-1, 1, 2, device=pixel_i.device)
        half_extent = (N * self.voxel_size_ang) / 2.0
        dz_ang = (z[None, :] * half_extent - z_focus[:, None] * half_extent)[:, :, None]

        alpha = self._convergence_params
        alpha = alpha if self.learn_convergence else alpha.detach()
        k = self._k_positions * (alpha / self._convergence_init)
        k_x = k[:, 0][None, None, :]
        k_y = k[:, 1][None, None, :]
        r_x = (k_x * (dz_ang + stig_2[0]) + k_y * stig_2[1]) * self.wavelength_ang
        r_y = (k_y * (dz_ang - stig_2[0]) + k_x * stig_2[1]) * self.wavelength_ang

        x = x0[:, None, None] + r_x / ((Nx * self.voxel_size_ang) / 2.0)
        y = y0[:, None, None] + r_y / ((Ny * self.voxel_size_ang) / 2.0)
        z = z[None, :, None].expand(batch_size, 2, self.num_rays)
        return torch.stack([x, y, z], dim=-1).reshape(batch_size, 2 * self.num_rays, 3)

    def sample_rays_in_box(self, p_minus: torch.Tensor, p_plus: torch.Tensor, ds: float):
        """
        Samples of the lines through p_minus and p_plus inside the [-1, 1]^3 box, at the
        centers of equal steps of about ds. Keeps the step per sample for integrate_rays.
        """
        span = p_plus - p_minus
        directions = span / span.norm(dim=-1, keepdim=True)
        origins = 0.5 * (p_plus + p_minus)
        t_enter, t_exit, valid = self._ray_box_intersections(origins, directions)
        lengths = torch.where(valid, t_exit - t_enter, torch.zeros_like(t_enter))

        n_samples = torch.ceil(lengths.detach() / ds).to(torch.long)
        n_samples = torch.where(valid, n_samples.clamp(min=1), torch.zeros_like(n_samples))
        idx = torch.arange(max(int(n_samples.max().item()), 1), device=origins.device)
        sample_mask = idx[None, :] < n_samples[:, None]
        steps = lengths / n_samples.clamp(min=1).to(lengths.dtype)
        t_vals = t_enter[:, None] + (idx[None, :].to(lengths.dtype) + 0.5) * steps[:, None]
        coords = origins[:, None, :] + t_vals[..., None] * directions[:, None, :]

        self._ray_meta = {
            "ray_ids": sample_mask.nonzero(as_tuple=False)[:, 0],
            "steps": steps,
            "num_subrays": len(origins),
        }
        return coords[sample_mask].to(self.device, dtype=torch.float32)

    @staticmethod
    def _ray_box_intersections(
        origins: torch.Tensor, directions: torch.Tensor, eps: float = 1.0e-8
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Entry and exit distances of each line into the [-1, 1]^3 box, and whether it hits."""
        parallel = directions.abs() < eps
        safe = torch.where(parallel, torch.ones_like(directions), directions)
        t0, t1 = (-1.0 - origins) / safe, (1.0 - origins) / safe
        t_lo = torch.where(parallel, torch.full_like(t0, -float("inf")), torch.minimum(t0, t1))
        t_hi = torch.where(parallel, torch.full_like(t1, float("inf")), torch.maximum(t0, t1))
        t_enter, t_exit = t_lo.max(dim=1).values, t_hi.min(dim=1).values
        inside_parallel = ((origins >= -1.0) & (origins <= 1.0)) | ~parallel
        valid = inside_parallel.all(dim=1) & (t_exit > t_enter)
        return t_enter, t_exit, valid

    def integrate_rays(
        self, rays: torch.Tensor, num_samples_per_ray: int, target_values_len: int
    ) -> torch.Tensor:
        """Mean over sub-rays of the line integral, from the densities of the last get_coords."""
        meta, self._ray_meta = self._ray_meta, None
        if meta is None:
            raise RuntimeError("integrate_rays needs the get_coords call of the same batch")
        per_sample = rays.reshape(-1).float() * meta["steps"][meta["ray_ids"]]
        per_subray = torch.zeros(meta["num_subrays"], device=per_sample.device)
        per_subray = per_subray.index_add(0, meta["ray_ids"], per_sample)
        return per_subray.view(target_values_len, self.num_rays).sum(dim=1) / self.num_rays

    def to(self, device: torch.device | str):
        for name in (
            "_k_positions",
            "_z_focus_params",
            "_defocus_group",
            "_defocus_offset",
            "_defocus_base_params",
            "_defocus_scale_params",
            "_stig_2_params",
            "_convergence_init",
            "_convergence_params",
        ):
            tensor = getattr(self, name, None)
            if tensor is not None:
                tensor.data = tensor.data.to(device)
        super().to(device)


DatasetModelType = TomographyINRDataset | TomographyPixDataset | TomographyFocalINRDataset
