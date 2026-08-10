#
# The original code is under the following copyright:
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE_GS.md file.
#
# For inquiries contact george.drettakis@inria.fr
#
# The modifications of the code are under the following copyright:
# Copyright (C) 2024, University of Liege, KAUST and University of Oxford
# TELIM research group, http://www.telecom.ulg.ac.be/
# IVUL research group, https://ivul.kaust.edu.sa/
# VGG research group, https://www.robots.ox.ac.uk/~vgg/
# All rights reserved.
# The modifications are under the LICENSE.md file.
#
# For inquiries contact jan.held@uliege.be
#
#
# Further modifications are under the following copyright:
# Copyright (C) 2026, Institut de Robotica i Informatica Industrial (CSIC-UPC)
# Barcelona, Spain. All rights reserved.
# The modifications are under the LICENSE.md file.
#
# For inquiries contact ojimenez@iri.upc.edu

import torch
import numpy as np
from utils.general_utils import inverse_sigmoid, get_expon_lr_func
from torch import nn
import os
from utils.system_utils import mkdir_p
from utils.sh_utils import RGB2SH
from simple_knn._C import distCUDA2
from utils.graphics_utils import BasicPointCloud
import math


def random_rotation_matrices(num_matrices, device='cpu'):
    """
    Returns a tensor of shape (num_matrices, 3, 3) containing 
    random 3D rotation matrices.
    """
    axis = torch.randn(num_matrices, 3, device=device)
    axis = axis / axis.norm(dim=-1, keepdim=True)
    
    angles = 2.0 * math.pi * torch.rand(num_matrices, device=device)
    sin_t = torch.sin(angles)
    cos_t = torch.cos(angles)
    
    K = torch.zeros(num_matrices, 3, 3, device=device)
    ux, uy, uz = axis[:, 0], axis[:, 1], axis[:, 2]
    K[:, 0, 1] = -uz
    K[:, 0, 2] =  uy
    K[:, 1, 0] =  uz
    K[:, 1, 2] = -ux
    K[:, 2, 0] = -uy
    K[:, 2, 1] =  ux
    
    K2 = K.bmm(K)
    
    I = torch.eye(3, device=device).unsqueeze(0).expand(num_matrices, -1, -1)
    
    sin_term = sin_t.view(-1, 1, 1) * K
    cos_term = (1.0 - cos_t).view(-1, 1, 1) * K2
    
    return I + sin_term + cos_term


def fibonacci_directions(nb_points, device='cpu'):
    """
    Generate nb_points points on the unit sphere using a Fibonacci approach.
    Returns a tensor of shape (nb_points, 3).
    """
    directions = []
    for i in range(nb_points):
        z_coord = 1.0 - (2.0 * i / (nb_points - 1))
        z_coord = torch.tensor(z_coord, device=device)
        radius_xy = torch.sqrt(1.0 - z_coord * z_coord)
        theta = math.pi * (3.0 - math.sqrt(5.0)) * i
        
        x_unit = radius_xy * torch.cos(torch.tensor(theta, device=device))
        y_unit = radius_xy * torch.sin(torch.tensor(theta, device=device))
        
        directions.append(torch.stack([x_unit, y_unit, z_coord]))
    return torch.stack(directions, dim=0)


def generate_triangles_in_chunks(x, y, z, radii, nb_points=3, chunk_size=2000):
    device = x.device

    num_centers = x.shape[0]

    base_dirs = fibonacci_directions(nb_points, device=device)
    out_points = torch.zeros(num_centers, nb_points, 3, device=device)

    for start_idx in range(0, num_centers, chunk_size):
        end_idx = min(start_idx + chunk_size, num_centers)

        x_chunk = x[start_idx:end_idx]
        y_chunk = y[start_idx:end_idx]
        z_chunk = z[start_idx:end_idx]
        r_chunk = radii[start_idx:end_idx]

        chunk_size_actual = x_chunk.shape[0]

        R_chunk = random_rotation_matrices(chunk_size_actual, device=device)

        for i in range(nb_points):
            dir_i = base_dirs[i]

            dir_i_expanded = dir_i.view(1, 3, 1).expand(chunk_size_actual, -1, -1)

            rotated = R_chunk.bmm(dir_i_expanded)
            rotated = rotated.squeeze(-1)

            scaled = rotated * r_chunk.view(-1, 1)

            centers = torch.stack([x_chunk, y_chunk, z_chunk], dim=1)

            result_pts = centers + scaled

            out_points[start_idx:end_idx, i, :] = result_pts

    return out_points


def densify_pcd_on_box(pcd: BasicPointCloud, num_new_points: int, scale_box: float = 1.0):
    """
    Densify the point cloud by sampling new points on all 6 faces of its (optionally scaled) bounding box.
    No assumption is made about axis orientation.
    Colors are assigned by nearest neighbor from the original point cloud.
    """
    import torch
    import numpy as np
    from scipy.spatial import cKDTree

    points_np = np.asarray(pcd.points)
    colors_np = np.asarray(pcd.colors)
    device = "cuda"

    min_xyz = points_np.min(axis=0)
    max_xyz = points_np.max(axis=0)
    center = (min_xyz + max_xyz) / 2.0
    half_size = (max_xyz - min_xyz) / 2.0
    half_size_scaled = half_size * scale_box
    min_xyz_scaled = center - half_size_scaled
    max_xyz_scaled = center + half_size_scaled

    faces = []
    axes = [0, 1, 2]
    for axis in axes:
        for is_min in [True, False]:
            fixed_val = min_xyz_scaled[axis] if is_min else max_xyz_scaled[axis]

            free_axes = [a for a in axes if a != axis]
            faces.append((axis, fixed_val, free_axes[0], free_axes[1]))

    num_faces = len(faces)
    points_per_face = num_new_points // num_faces
    extras = num_new_points % num_faces

    new_points = []
    for i, (fixed_axis, fixed_val, var_axis1, var_axis2) in enumerate(faces):
        n = points_per_face + (1 if i < extras else 0)
        v1_min, v1_max = min_xyz_scaled[var_axis1], max_xyz_scaled[var_axis1]
        v2_min, v2_max = min_xyz_scaled[var_axis2], max_xyz_scaled[var_axis2]
        v1 = np.random.uniform(v1_min, v1_max, n)
        v2 = np.random.uniform(v2_min, v2_max, n)
        pts = np.zeros((n, 3))
        pts[:, fixed_axis] = fixed_val
        pts[:, var_axis1] = v1
        pts[:, var_axis2] = v2
        new_points.append(pts)
    new_points = np.concatenate(new_points, axis=0)

    kdtree = cKDTree(points_np)
    _, idxs = kdtree.query(new_points, k=1)
    new_colors = colors_np[idxs]

    new_points_torch = torch.tensor(new_points, dtype=torch.float32, device=device)
    new_colors_torch = torch.tensor(new_colors, dtype=torch.float32, device=device)

    return new_points_torch, new_colors_torch


class TriangleModel:
    def setup_functions(self):
        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid
        self.exponential_activation = lambda x: 0.01 + torch.exp(x)
        self.inverse_exponential_activation = lambda y: torch.log(y - 0.01)
        # Softplus and its inverse for delta (corner rounding radius)
        self.softplus_activation = torch.nn.functional.softplus
        self.inverse_softplus_activation = lambda y: torch.log(torch.exp(y) - 1.0)

    def __init__(self, sh_degree : int, n_subdivisions: int = 3):
        self._triangles_points = torch.empty(0)
        self._sigma = torch.empty(0)
        self.active_sh_degree = 0
        self.max_sh_degree = sh_degree  
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._opacity = torch.empty(0)
        self.max_radii2D = torch.empty(0)
        self.max_density_factor = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.spatial_lr_scale = 0

        self._mask = torch.empty(0)

        self.max_scaling = torch.empty(0)

        self._delta = torch.empty(0)

        self._num_points_per_triangle = torch.empty(0)
        self._cumsum_of_points_per_triangle = torch.empty(0)
        self._number_of_points = 0

        self.split_size = 0

        self.triangle_area = 0
        self.image_size = 0
        self.importance_score = 0

        self.nb_points = 0

        self.large = False

        # Edge deformation parameters
        self._edge_control_points = torch.empty(0)
        self.n_edge_subdivisions = (
            n_subdivisions  # Default number of subdivision points per edge
        )
        self.max_noise_factor = 0.1

        self.setup_functions()

    def save(self, path):
        mkdir_p(path)

        point_cloud_state_dict = {}

        point_cloud_state_dict["triangles_points"] = self._triangles_points
        point_cloud_state_dict["sigma"] = self._sigma
        point_cloud_state_dict["active_sh_degree"] = self.active_sh_degree
        point_cloud_state_dict["features_dc"] = self._features_dc
        point_cloud_state_dict["features_rest"] = self._features_rest
        point_cloud_state_dict["opacity"] = self._opacity
        point_cloud_state_dict["edge_control_points"] = self._edge_control_points
        point_cloud_state_dict["delta"] = self._delta

        torch.save(point_cloud_state_dict, os.path.join(path, 'point_cloud_state_dict.pt'))

        hyperparameters = {}

        hyperparameters["max_radii2D"] = self.max_radii2D
        hyperparameters["denom"] = self.denom
        hyperparameters["spatial_lr_scale"] = self.spatial_lr_scale
        hyperparameters["num_points_per_triangle"] = self._num_points_per_triangle
        hyperparameters["cumsum_of_points_per_triangle"] = self._cumsum_of_points_per_triangle
        hyperparameters["number_of_points"] = self._number_of_points
        hyperparameters["max_scaling"] = self.max_scaling
        hyperparameters["max_density_factor"] = self.max_density_factor

        torch.save(hyperparameters, os.path.join(path, 'hyperparameters.pt'))

    def load(self, path):
        point_cloud_state_dict = torch.load(os.path.join(path, 'point_cloud_state_dict.pt'))

        shapes = point_cloud_state_dict["triangles_points"]
        max_shape = shapes.shape[0]
        print(f"Loaded {max_shape} triangle shapes")

        i = 0
        plus = max_shape

        self._triangles_points = point_cloud_state_dict["triangles_points"][i:i+plus].to("cuda").to(torch.float32).detach().clone().requires_grad_(True)
        self._sigma = point_cloud_state_dict["sigma"][i:i+plus].to("cuda").to(torch.float32).detach().clone().requires_grad_(True)
        self.active_sh_degree = point_cloud_state_dict["active_sh_degree"] 
        self._features_dc = point_cloud_state_dict["features_dc"][i:i+plus].to("cuda").to(torch.float32).detach().clone().requires_grad_(True)
        self._features_rest = point_cloud_state_dict["features_rest"][i:i+plus].to("cuda").to(torch.float32).detach().clone().requires_grad_(True)
        self._opacity = point_cloud_state_dict["opacity"][i:i+plus].to("cuda").to(torch.float32).detach().clone().requires_grad_(True)
        
        self._mask = nn.Parameter(torch.ones((self._triangles_points.size(0), 1), device="cuda").requires_grad_(True))

        num_points_per_triangle = []
        for idx in range(self._triangles_points.size(0)):
            num_points_per_triangle.append(self._triangles_points[idx].shape[0])
        tensor_num_points_per_triangle = torch.tensor(num_points_per_triangle, dtype=torch.int, device='cuda:0')
        cumsum_of_points_per_triangle = torch.cumsum(torch.nn.functional.pad(tensor_num_points_per_triangle, (1,0), value=0), 0, dtype=torch.int)[:-1]
        number_of_points = self._triangles_points.shape[0]

        # Load edge control points for deformation if they exist in the saved state
        # For backward compatibility, check if the key exists in the saved dictionary
        if "edge_control_points" in point_cloud_state_dict:
            self._edge_control_points = (
                point_cloud_state_dict["edge_control_points"]
                .to("cuda")
                .to(torch.float32)
                .detach()
                .clone()
                .requires_grad_(True)
            )
            # Infer n_subdivisions from the loaded tensor
            loaded_n_subdivisions = self._edge_control_points.shape[2]
            if loaded_n_subdivisions != self.n_edge_subdivisions:
                print(
                    f"Updating n_subdivisions from {self.n_edge_subdivisions} to {loaded_n_subdivisions} based on loaded model."
                )
                self.n_edge_subdivisions = loaded_n_subdivisions
            print(
                f"Loaded edge control points with shape: {self._edge_control_points.shape}"
            )
        else:
            # Initialize edge control points for deformation (for old models without this saved parameter)
            # Shape: [num_triangles, 3 edges, n_subdivisions] - stores displacement magnitudes only
            edge_control_points = torch.zeros(
                (number_of_points, 3, self.n_edge_subdivisions),
                dtype=torch.float,
                device="cuda",
            )
            self._edge_control_points = nn.Parameter(
                edge_control_points.requires_grad_(True)
            )
            print(
                f"Initialized edge control points with shape: {self._edge_control_points.shape}"
            )
            print(
                f"Edge control points memory usage: {self._edge_control_points.numel() * 4 / 1024 / 1024:.2f} MB"
            )

        if "delta" in point_cloud_state_dict:
            loaded_delta = (
                point_cloud_state_dict["delta"][i : i + plus]
                .to("cuda")
                .to(torch.float32)
                .detach()
                .clone()
            )
            if loaded_delta.shape[0] != number_of_points:
                print(
                    f"WARNING: Loaded delta key mismatch points! Loaded: {loaded_delta.shape}, Expected: {number_of_points}. Re-initializing."
                )
                delta = self.inverse_softplus_activation(
                    torch.ones((number_of_points, 1), dtype=torch.float, device="cuda")
                    * 0.1
                )
                self._delta = nn.Parameter(delta.requires_grad_(True))
            else:
                self._delta = nn.Parameter(loaded_delta.requires_grad_(True))
            print(f"Loaded delta with shape: {self._delta.shape}")
        else:
            # Initialize delta (corner rounding ratio in barycentric space)
            # In the CUDA kernel: k = delta_ratio * BARY_INRADIUS (0.211)
            # 0.1 gives k ≈ 0.021 (~10% of inradius), crisp corners with gradient flow
            delta = self.inverse_softplus_activation(
                torch.ones((number_of_points, 1), dtype=torch.float, device="cuda")
                * 0.1
            )
            self._delta = nn.Parameter(delta.requires_grad_(True))
            print("Initialized delta with default value 0.1 (barycentric ratio)")

        self._num_points_per_triangle = tensor_num_points_per_triangle
        self._cumsum_of_points_per_triangle = cumsum_of_points_per_triangle
        self._number_of_points = number_of_points

        l = [
            {'params': [self._features_dc], 'lr': 0.00001, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': 0.00001 / 20.0, "name": "f_rest"},
            {'params': [self._opacity], 'lr': 0.00001, "name": "opacity"},
            {'params': [self._triangles_points], 'lr': 0.00001, "name": "triangles_points"},
            {'params': [self._sigma], 'lr': 0.00001, "name": "sigma"},
            {'params': [self._mask], 'lr':  0.00001, "name": "mask"},
            {'params': [self._edge_control_points], 'lr':  0.00001, "name": "edge_control_points"},
            {'params': [self._delta], 'lr':  0.00001, "name": "delta"}
        ]

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)

    def capture(self):
        return (
            self.active_sh_degree,
            self._features_dc,
            self._features_rest,
            self._opacity,
            self.max_radii2D,
            self.denom,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
        )
    
    def restore(self, model_args, training_args):
        (self.active_sh_degree, 
        self._features_dc, 
        self._features_rest,
        self._opacity,
        self.max_radii2D, 
        denom,
        opt_dict, 
        self.spatial_lr_scale) = model_args
        self.training_setup(training_args)
        self.denom = denom
        self.optimizer.load_state_dict(opt_dict)

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    @property
    def get_triangles_points_flatten(self):
        return self._triangles_points.flatten(0)
  
    @property
    def get_triangles_points(self):
        return self._triangles_points
    
    @property
    def get_max_scaling(self):
        return self.max_scaling
    
    @property
    def get_sigma(self):
        return self.exponential_activation(self._sigma)

    @property
    def get_delta(self):
        # Use softplus activation for delta (positive, but more linear than exp)
        # softplus(x) = log(1 + exp(x)), which is smooth and monotonic
        # For geometric corner rounding, we want direct pixel-based control
        return torch.nn.functional.softplus(self._delta)

    @property
    def get_features(self):
        features_dc = self._features_dc
        features_rest = self._features_rest
        return torch.cat((features_dc, features_rest), dim=1)
    
    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)
    
    @property
    def get_num_points_per_triangle(self):
        return self._num_points_per_triangle
    
    @property
    def get_cumsum_of_points_per_triangle(self):
        return self._cumsum_of_points_per_triangle
    
    @property
    def get_number_of_points(self):
        return self._number_of_points

    @property
    def edge_control_points(self):
        """Returns edge control points for deformation (used by renderer)"""
        return self._edge_control_points

    @edge_control_points.setter
    def edge_control_points(self, value):
        """Allows setting edge control points."""
        if isinstance(value, torch.Tensor) and not isinstance(value, nn.Parameter):
            self._edge_control_points = nn.Parameter(value.requires_grad_(True))
        else:
            self._edge_control_points = value

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    def fibonacci_sphere(self, samples=1000):
        points = []
        phi = math.pi * (math.sqrt(5.) - 1.)

        for i in range(samples):
            y = 1 - (i / float(samples - 1)) * 2
            radius = math.sqrt(1 - y * y)

            theta = phi * i 

            x = math.cos(theta) * radius
            z = math.sin(theta) * radius

            points.append((x, y, z))

        return np.asarray(points)

    def create_from_pcd(self, pcd : BasicPointCloud, spatial_lr_scale : float, opacity : float, init_size : float, nb_points: int, set_sigma : float, set_delta : float, no_dome: bool):
        self.spatial_lr_scale = spatial_lr_scale
        pcd_points = np.asarray(pcd.points)
        total_number_of_points = pcd_points.shape[0]
        shapes_to_add = int(total_number_of_points * 0.05)
        radius = np.max(np.abs(pcd_points))
        sky_box_points = self.fibonacci_sphere(shapes_to_add) * radius
        pcd_colors = np.asarray(pcd.colors)

        if no_dome:
            total_points = pcd_points
            total_colors = pcd_colors
        else:
            total_points = np.concatenate([sky_box_points, pcd_points], axis=0)
            total_colors = np.concatenate([np.ones_like(sky_box_points), pcd_colors], axis=0)

        self.nb_points = nb_points
        self.spatial_lr_scale = spatial_lr_scale

        fused_point_cloud = torch.tensor(np.asarray(total_points)).float().cuda()
        fused_color = RGB2SH(torch.tensor(np.asarray(total_colors)).float().cuda())

        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features[:, :3, 0 ] = fused_color
        features[:, 3:, 1:] = 0.0

        x, y, z = fused_point_cloud[:, 0], fused_point_cloud[:, 1], fused_point_cloud[:, 2]

        x_min, x_max = torch.min(x), torch.max(x)
        y_min, y_max = torch.min(y), torch.max(y)
        z_min, z_max = torch.min(z), torch.max(z)
        width = x_max - x_min
        height = y_max - y_min
        depth = z_max - z_min
        scene_size = max(width, height, depth)

        if scene_size > 300:
            print("Scene is large, we increase the threshold")
            self.large = True

        dist2 = torch.clamp_min(distCUDA2(torch.from_numpy(np.asarray(total_points)).float().cuda()), 0.0000001)
        
        radii = init_size * torch.sqrt(dist2).unsqueeze(1)

        points_per_triangle = generate_triangles_in_chunks(x, y, z, radii, nb_points)

        num_points_per_triangle = []
        for i in range(points_per_triangle.size(0)):
            num_points_per_triangle.append(points_per_triangle[i].shape[0])
        tensor_num_points_per_triangle = torch.tensor(num_points_per_triangle, dtype=torch.int, device='cuda:0')
        cumsum_of_points_per_triangle = torch.cumsum(torch.nn.functional.pad(tensor_num_points_per_triangle, (1,0), value=0), 0, dtype=torch.int)[:-1]
        number_of_points = points_per_triangle.shape[0]

        opacities = inverse_sigmoid(opacity * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))
        sigmas = self.inverse_exponential_activation(torch.ones((number_of_points, 1), dtype=torch.float, device="cuda") *  set_sigma)
                    
        self._features_dc = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self._triangles_points = nn.Parameter(points_per_triangle.to('cuda').requires_grad_(True))
        self._sigma = nn.Parameter(sigmas.requires_grad_(True))

        # Initialize delta (corner rounding ratio in barycentric space)
        # In the CUDA kernel: k = delta_ratio * BARY_INRADIUS (0.211)
        # Small delta (~0.1) = crisp triangle corners, large delta (~1.0) = very rounded
        delta = self.inverse_softplus_activation(
            torch.ones((number_of_points, 1), dtype=torch.float, device="cuda")
            * set_delta
        )
        self._delta = nn.Parameter(delta.requires_grad_(True))
        self._num_points_per_triangle = tensor_num_points_per_triangle
        self._cumsum_of_points_per_triangle = cumsum_of_points_per_triangle
        self._number_of_points = number_of_points
        self.max_scaling = torch.zeros((fused_point_cloud.shape[0]), dtype=torch.float, device="cuda")
        self.max_radii2D = torch.zeros((fused_point_cloud.shape[0]), dtype=torch.float, device="cuda")
        self.max_density_factor = torch.zeros((fused_point_cloud.shape[0]), dtype=torch.float, device="cuda")
        self._mask = nn.Parameter(torch.ones((fused_point_cloud.shape[0], 1), device="cuda").requires_grad_(True))
        self.triangle_area = torch.zeros((fused_point_cloud.shape[0]), dtype=torch.float, device="cuda")
        self.image_size = torch.zeros((fused_point_cloud.shape[0]), dtype=torch.float, device="cuda")
        self.importance_score = torch.zeros((fused_point_cloud.shape[0]), dtype=torch.float, device="cuda")

        # Initialize edge control points for deformation
        # Shape: [num_triangles, 3 edges, n_subdivisions] - stores displacement magnitudes only
        # Start at 0 and let the learning rate and gradients drive the deformation
        edge_control_points = torch.zeros(
            (number_of_points, 3, self.n_edge_subdivisions),
            dtype=torch.float,
            device="cuda",
        )
        self._edge_control_points = nn.Parameter(
            edge_control_points.requires_grad_(True)
        )

    def training_setup(self, training_args, lr_mask, lr_features, lr_opacity, lr_sigma, lr_triangles_points_init, lr_edge_deformation, lr_delta):
        self.denom = torch.zeros((self.get_triangles_points.shape[0], 1), device="cuda")

        # Store training args for freeze schedule access
        self.training_args = training_args

        self.split_size = training_args.split_size
        self.lr_sigma = lr_sigma
        self.start_lr_sigma = training_args.start_lr_sigma
        self.max_noise_factor = training_args.max_noise_factor

        self.add_shape = training_args.add_shape

        l = [
            {'params': [self._features_dc], 'lr': lr_features, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': lr_features / 20.0, "name": "f_rest"},
            {'params': [self._opacity], 'lr': lr_opacity, "name": "opacity"},
            {'params': [self._triangles_points], 'lr': lr_triangles_points_init, "name": "triangles_points"},
            {'params': [self._sigma], 'lr': lr_sigma, "name": "sigma"},
            {'params': [self._mask], 'lr':  0, "name": "mask"},
            {'params': [self._edge_control_points], 'lr': lr_edge_deformation, "name": "edge_control_points"},
            {'params': [self._delta], 'lr': lr_delta, "name": "delta"}
        ]

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)

        self.triangle_scheduler_args = get_expon_lr_func(lr_init=lr_triangles_points_init,
                                                        lr_final=lr_triangles_points_init/100,
                                                        lr_delay_mult=training_args.position_lr_delay_mult,
                                                        max_steps=training_args.position_lr_max_steps)

        self.edge_deformation_scheduler_args = get_expon_lr_func(
            lr_init=lr_edge_deformation,
            lr_final=lr_edge_deformation / 100,
            lr_delay_mult=training_args.position_lr_delay_mult,
            max_steps=training_args.position_lr_max_steps,
        )


    def reset_sigma(self):
        new_sigma = self.inverse_exponential_activation(torch.ones((self._opacity.shape[0], 1), dtype=torch.float, device="cuda"))
        optimizable_tensors = self.replace_tensor_to_optimizer(new_sigma, "sigma")
        self._sigma = optimizable_tensors["sigma"]
        print("changed sigma to 1")

    def update_learning_rate(self, iteration):
        """Learning rate scheduling per step.

        Implements two strategies to encourage edge control point usage:
        1. Deformation LR delay: edge_control_points LR is 0 for the first
           `deformation_delay` iterations so vertices settle first.
        2. Periodic vertex freezing: after `freeze_start`, every `freeze_period`
           iters we freeze vertex LR for `freeze_duration` iters and boost edge
           deformation LR by `deformation_boost`x, forcing the optimizer to use
           control points for fine detail.

        All parameters are configurable via CLI (see OptimizationParams).
        """
        # Read freeze schedule from training args (with backwards-compatible defaults)
        args = getattr(self, "training_args", None)
        freeze_start = getattr(args, "freeze_start", 5000) if args else 5000
        freeze_period = getattr(args, "freeze_period", 2000) if args else 2000
        freeze_duration = getattr(args, "freeze_duration", 200) if args else 200
        boost_factor = getattr(args, "deformation_boost", 2.0) if args else 2.0
        deformation_delay = getattr(args, "deformation_delay", 3000) if args else 3000

        # Determine if we are in a vertex-freeze window
        vertex_freeze = False
        deformation_boost = 1.0
        if freeze_period > 0 and iteration > freeze_start:
            cycle_pos = (iteration - freeze_start) % freeze_period
            if cycle_pos < freeze_duration:
                vertex_freeze = True
                deformation_boost = boost_factor

        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "triangles_points":
                if vertex_freeze:
                    param_group["lr"] = 0.0
                else:
                    lr = self.triangle_scheduler_args(iteration)
                    param_group["lr"] = lr
            elif param_group["name"] == "edge_control_points":
                if iteration < deformation_delay:
                    # Delay: let vertices settle before enabling deformation
                    param_group["lr"] = 0.0
                else:
                    lr = self.edge_deformation_scheduler_args(iteration)
                    param_group["lr"] = lr * deformation_boost

        # Return the triangles_points LR for compatibility
        return self.triangle_scheduler_args(iteration)

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
    

        return optimizable_tensors
    
    def replace_tensors_to_optimizer(self, inds=None):
        tensors_dict = {"triangles_points": self._triangles_points,
            "f_dc": self._features_dc,
            "f_rest": self._features_rest,
            "opacity": self._opacity,
            "sigma" : self._sigma,
            "mask": self._mask,
            "edge_control_points": self._edge_control_points,
            "delta": self._delta}

        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            assert len(group["params"]) == 1
            tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)

            if stored_state is None:
                print(
                    f"Warning: No optimizer state found for parameter '{group['name']}', initializing..."
                )
                stored_state = {
                    "exp_avg": torch.zeros_like(tensor),
                    "exp_avg_sq": torch.zeros_like(tensor),
                }

            if inds is not None:
                stored_state["exp_avg"][inds] = 0
                stored_state["exp_avg_sq"][inds] = 0
            else:
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

            # Remove old parameter from optimizer state if it exists
            if group["params"][0] in self.optimizer.state:
                del self.optimizer.state[group['params'][0]]

            group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
            self.optimizer.state[group['params'][0]] = stored_state

            optimizable_tensors[group["name"]] = group["params"][0]

        self._triangles_points = optimizable_tensors["triangles_points"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._sigma = optimizable_tensors["sigma"] 
        self._mask = optimizable_tensors["mask"]
        self._edge_control_points = optimizable_tensors["edge_control_points"]
        self._delta = optimizable_tensors["delta"]

        torch.cuda.empty_cache()
        
        return optimizable_tensors

    def densification_postfix(self, new_triangles_points, new_features_dc, new_features_rest, new_opacities, new_sigma, new_mask, new_edge_control_points, new_delta):
        d = {"triangles_points": new_triangles_points,
        "f_dc": new_features_dc,
        "f_rest": new_features_rest,
        "opacity": new_opacities,
        "sigma" : new_sigma,
        "mask": new_mask,
        "edge_control_points": new_edge_control_points,
        "delta": new_delta}

        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._triangles_points = optimizable_tensors["triangles_points"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._sigma = optimizable_tensors["sigma"]
        self._mask = optimizable_tensors["mask"]
        self._edge_control_points = optimizable_tensors["edge_control_points"]
        self._delta = optimizable_tensors["delta"]

        self.denom = torch.zeros((self.get_triangles_points.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self.get_triangles_points.shape[0]), device="cuda")
        self.max_density_factor = torch.zeros((self.get_triangles_points.shape[0]), device="cuda")
        self.triangle_area = torch.zeros((self.get_triangles_points.shape[0]), device="cuda")

        self.max_scaling = torch.cat((self.max_scaling, torch.zeros(new_opacities.shape[0], device="cuda")),dim=0)

        num_points_per_triangle = []
        for i in range(self._triangles_points.size(0)):
            num_points_per_triangle.append(self._triangles_points[i].shape[0])
        tensor_num_points_per_triangle = torch.tensor(num_points_per_triangle, dtype=torch.int, device='cuda:0')
        cumsum_of_points_per_triangle = torch.cumsum(torch.nn.functional.pad(tensor_num_points_per_triangle, (1,0), value=0), 0, dtype=torch.int)[:-1]
        number_of_points = self._triangles_points.shape[0]

        self._num_points_per_triangle = tensor_num_points_per_triangle
        self._cumsum_of_points_per_triangle = cumsum_of_points_per_triangle
        self._number_of_points = number_of_points

    def _update_params_small(self, idxs):
        new_triangles_points = self._triangles_points[idxs]
        n = new_triangles_points.shape[0]

        v1 = new_triangles_points[:, 1] - new_triangles_points[:, 0]
        v2 = new_triangles_points[:, 2] - new_triangles_points[:, 0]
        normals = torch.cross(v1, v2, dim=1)                  
        normals = normals / (normals.norm(dim=1, keepdim=True) + 1e-9) 

        min_coords = new_triangles_points.min(dim=1).values
        max_coords = new_triangles_points.max(dim=1).values
        shape_sizes = max_coords - min_coords

        max_noise_factor = self.max_noise_factor
        noise_scale = shape_sizes * max_noise_factor
        noise = (torch.rand(n, 1, 3, device=new_triangles_points.device) - 0.5) * noise_scale.unsqueeze(1)

        dot_products = (noise * normals.unsqueeze(1)).sum(dim=-1, keepdim=True)
        noise_in_plane = noise - dot_products * normals.unsqueeze(1)

        new_triangles_points_noisy = new_triangles_points + noise_in_plane

        opacity_old = self.get_opacity[idxs]
        opacity_new = inverse_sigmoid(1.0 - torch.pow(1.0 - opacity_old, 1.0 / 2))
        
        return (torch.cat([self._triangles_points[idxs], new_triangles_points_noisy], dim=0),
                torch.cat([self._features_dc[idxs], self._features_dc[idxs]], dim=0),
                torch.cat([self._features_rest[idxs], self._features_rest[idxs]], dim=0),
                torch.cat([opacity_new, opacity_new], dim=0),
                torch.cat([self._sigma[idxs], self._sigma[idxs]], dim=0),
                torch.cat([self._mask[idxs], torch.ones((n, 1), device=self._mask.device)], dim=0),
                torch.cat([self._edge_control_points[idxs], torch.zeros_like(self._edge_control_points[idxs])], dim=0),
                torch.cat([self._delta[idxs], self._delta[idxs]], dim=0))

    def _interpolate_edge_control_points(self, original_control_points):
        """
        Interpolate edge control points for splitting a triangle into 4.
        original_control_points: [N, 3, n_subdivisions]
        Returns: [4*N, 3, n_subdivisions]
        """
        N, _, n_sub = original_control_points.shape
        device = original_control_points.device

        # Initialize new control points with zeros
        new_control_points = torch.zeros(
            (4 * N, 3, n_sub), dtype=torch.float32, device=device
        )

        # Helper to interpolate 1D control points
        # We need to split the edge deformations into two halves
        # Since control points are just displacement magnitudes, we can sample them
        # We assume the control points are evenly spaced along the edge

        # Create sampling indices for first and second half
        # Original points are at t = (i+1)/(n_sub+1) for i in 0..n_sub-1
        # New points for first half should be at t' = (i+1)/(n_sub+1) * 0.5
        # New points for second half should be at t' = 0.5 + (i+1)/(n_sub+1) * 0.5

        t_orig = torch.linspace(0, 1, n_sub + 2, device=device)[1:-1]  # Exclude 0 and 1
        t_first = t_orig * 0.5
        t_second = 0.5 + t_orig * 0.5

        # We use linear interpolation to sample values from original control points
        # Add 0 at start and end for interpolation
        padded_cp = torch.cat(
            [
                torch.zeros((N, 3, 1), device=device),
                original_control_points,
                torch.zeros((N, 3, 1), device=device),
            ],
            dim=2,
        )  # [N, 3, n_sub+2]

        # Function to interpolate
        def interpolate_1d(values, query_t):
            # values: [N, 3, n_sub+2]
            # query_t: [n_sub]
            # Map query_t to indices in values
            # t=0 -> index 0, t=1 -> index n_sub+1

            indices = query_t * (n_sub + 1)
            idx_floor = torch.floor(indices).long()
            idx_ceil = torch.ceil(indices).long()
            alpha = indices - idx_floor

            # Clamp indices
            idx_floor = torch.clamp(idx_floor, 0, n_sub + 1)
            idx_ceil = torch.clamp(idx_ceil, 0, n_sub + 1)

            # Gather values
            # We need to broadcast query_t across N and 3
            val_floor = torch.gather(
                values, 2, idx_floor.view(1, 1, -1).expand(N, 3, -1)
            )
            val_ceil = torch.gather(values, 2, idx_ceil.view(1, 1, -1).expand(N, 3, -1))

            return val_floor * (1 - alpha).view(1, 1, -1) + val_ceil * alpha.view(
                1, 1, -1
            )

        cp_first_half = interpolate_1d(padded_cp, t_first)  # [N, 3, n_sub]
        cp_second_half = interpolate_1d(padded_cp, t_second)  # [N, 3, n_sub]

        # Assign to new triangles
        # T1 (A, M_AB, M_AC)
        # Edge 0 (A->M_AB): First half of AB (Edge 0 of original)
        # Edge 1 (M_AB->M_AC): Internal (0)
        # Edge 2 (M_AC->A): Second half of CA (Edge 2 of original) -> REVERSED direction relative to CA?
        # Wait, CA is C->A. M_AC->A is the second half of CA.
        # Let's trace directions:
        # Original: A->B (0), B->C (1), C->A (2)
        # T1: A->M_AB, M_AB->M_AC, M_AC->A
        # A->M_AB is first half of A->B. Correct.
        # M_AC->A is second half of C->A. Correct.

        new_control_points[0::4, 0] = cp_first_half[:, 0]
        new_control_points[0::4, 2] = cp_second_half[:, 2]

        # T2 (B, M_AB, M_BC) -> Vertices: B, M_AB, M_BC (Wait, orientation?)
        # Original T2 in _update_params is: B, M_AB, M_BC
        # Edges: B->M_AB, M_AB->M_BC, M_BC->B
        # B->M_AB is REVERSE of M_AB->B, which is second half of A->B.
        # So B->M_AB is REVERSE of second half of A->B.
        # M_BC->B is REVERSE of B->M_BC, which is first half of B->C.
        # So M_BC->B is REVERSE of first half of B->C.

        # Helper to reverse control points
        def reverse_cp(cp):
            return torch.flip(cp, dims=[-1])

        new_control_points[1::4, 0] = reverse_cp(cp_second_half[:, 0])
        new_control_points[1::4, 2] = reverse_cp(cp_first_half[:, 1])

        # T3 (C, M_AC, M_BC) -> Vertices: C, M_AC, M_BC
        # Edges: C->M_AC, M_AC->M_BC, M_BC->C
        # C->M_AC is first half of C->A.
        # M_BC->C is second half of B->C.

        new_control_points[2::4, 0] = cp_first_half[:, 2]
        new_control_points[2::4, 2] = cp_second_half[:, 1]

        # T4 (M_AB, M_AC, M_BC) -> Vertices: M_AB, M_AC, M_BC
        # All edges are internal -> 0

        return new_control_points

    def _update_params(self, selected_indices):
        selected_triangles_points = self._triangles_points[selected_indices]

        A = selected_triangles_points[:, 0, :]
        B = selected_triangles_points[:, 1, :]
        C = selected_triangles_points[:, 2, :]

        M_AB = (A + B) / 2
        M_AC = (A + C) / 2
        M_BC = (B + C) / 2

        sub1 = torch.stack([A, M_AB, M_AC], dim=1)
        sub2 = torch.stack([B, M_AB, M_BC], dim=1)
        sub3 = torch.stack([C, M_AC, M_BC], dim=1)
        sub4 = torch.stack([M_AB, M_AC, M_BC], dim=1)

        new_triangles_points = torch.cat([sub1, sub2, sub3, sub4], dim=0)

        new_features_dc = self._features_dc[selected_indices].repeat(4, 1, 1)
        new_features_rest = self._features_rest[selected_indices].repeat(4, 1, 1)
        new_opacities = self._opacity[selected_indices].repeat(4, 1)
        new_sigma = self._sigma[selected_indices].repeat(4, 1)
        new_mask = torch.ones_like(self._mask[selected_indices].repeat(4, 1))
        new_edge_control_points = self._interpolate_edge_control_points(
            self._edge_control_points[selected_indices]
        )
        new_delta = self._delta[selected_indices].repeat(4, 1)

        return new_triangles_points, new_features_dc, new_features_rest, new_opacities, new_sigma, new_mask, new_edge_control_points, new_delta

    def _sample_alives(self, probs, num, big_mask, alive_indices=None):
        # Debug: Check for NaN values and their source
        if torch.isnan(probs).any():
            print(
                f"NaN detected in probs before processing! NaN count: {torch.isnan(probs).sum().item()}"
            )
            print(
                f"Probs stats - min: {probs.min().item()}, max: {probs.max().item()}, mean: {probs.mean().item()}"
            )

            # Check which parameters are causing NaN
            if hasattr(self, "_opacity") and torch.isnan(self._opacity).any():
                print(f"NaN found in _opacity parameter!")
            if hasattr(self, "_sigma") and torch.isnan(self._sigma).any():
                print(f"NaN found in _sigma parameter!")
            if (
                hasattr(self, "_triangles_points")
                and torch.isnan(self._triangles_points).any()
            ):
                print(f"NaN found in _triangles_points parameter!")
            if (
                hasattr(self, "_edge_control_points")
                and torch.isnan(self._edge_control_points).any()
            ):
                print(f"NaN found in _edge_control_points parameter!")

        probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
        probs = torch.clamp(probs, min=0.0)

        # Check if all probabilities are zero after NaN cleaning
        positive_count = (probs > 0).sum().item()
        if positive_count == 0:
            print("ERROR: All probabilities are zero after NaN processing!")
            print(
                f"Requested samples: {num}, but only {positive_count} positive probabilities available"
            )
            # Return empty tensor to signal \"no candidates\" for this iteration.
            device = probs.device
            return torch.empty(0, dtype=torch.long, device=device)

        probs = probs / (probs.sum() + torch.finfo(torch.float32).eps)
        sampled_idxs = torch.multinomial(
            probs, min(num, positive_count), replacement=False
        )

        if alive_indices is not None:
            sampled_idxs = alive_indices[sampled_idxs]

        device = probs.device
        cost_true = torch.tensor(3, dtype=torch.int64, device=device)
        cost_false = torch.tensor(1, dtype=torch.int64, device=device)
        costs = torch.where(big_mask[sampled_idxs], cost_true, cost_false)
        
        cum_costs = torch.cumsum(costs, dim=0)
        
        cutoff_idx = (cum_costs >= num).nonzero(as_tuple=True)[0]
        if cutoff_idx.numel() > 0:
            cutoff = cutoff_idx[0].item() + 1 
        else:
            cutoff = sampled_idxs.numel()
        return sampled_idxs[:cutoff]

    def prune_points(self, mask):
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._triangles_points = optimizable_tensors["triangles_points"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._sigma = optimizable_tensors["sigma"]
        self._mask = optimizable_tensors["mask"]
        self._edge_control_points = optimizable_tensors["edge_control_points"]
        self._delta = optimizable_tensors["delta"]

        num_points_per_triangle = []
        for i in range(self._triangles_points.size(0)):
            num_points_per_triangle.append(self._triangles_points[i].shape[0])
        tensor_num_points_per_triangle = torch.tensor(num_points_per_triangle, dtype=torch.int, device='cuda:0')
        cumsum_of_points_per_triangle = torch.cumsum(torch.nn.functional.pad(tensor_num_points_per_triangle, (1,0), value=0), 0, dtype=torch.int)[:-1]
        number_of_points = self._triangles_points.shape[0]

        self._num_points_per_triangle = tensor_num_points_per_triangle
        self._cumsum_of_points_per_triangle = cumsum_of_points_per_triangle
        self._number_of_points = number_of_points

    def add_new_gs(self, cap_max, oddGroup=True, dead_mask=None):
        current_num_points = self._opacity.shape[0]
        target_num = min(cap_max, int(self.add_shape * current_num_points))
        num_gs = max(0, target_num - current_num_points)

        num_gs += dead_mask.sum()

        if num_gs <= 0:
            return 0

        if oddGroup:
            probs = self.get_opacity.squeeze(-1) 
        else:
            eps = torch.finfo(torch.float32).eps
            probs = self.get_sigma.squeeze(-1) 
            probs = 1 / (probs + eps)
            
        probs[dead_mask] = 0

        compar = self.image_size
        big_mask   = compar > self.split_size

        add_idx = self._sample_alives(probs=probs, num=num_gs, big_mask=big_mask)

        # If there are no valid candidates (all probs were zero), skip this
        # densification step gracefully. This prevents downstream code from
        # assuming that add_idx is non-empty.
        if add_idx.numel() == 0:
            print(
                "[densify] Skipping add_new_gs: no positive-probability candidates this iteration."
            )
            return 0

        big_mask   = compar[add_idx] > self.split_size
        small_mask = ~big_mask
        big_indices   = add_idx[big_mask]
        small_indices = add_idx[small_mask]

        num_big = big_indices.shape[0]
        if num_big > 0:
            (split_triangles_points,
            split_features_dc,
            split_features_rest,
            split_opacity,
            split_sigma,
            split_mask,
            split_edge_control_points,
            split_delta) = self._update_params(big_indices)

        else:
            split_triangles_points  = torch.empty((0, 3, 3),   device=self._triangles_points.device)
            split_features_dc    = torch.empty((0,) + self._features_dc.shape[1:],   device=self._features_dc.device)
            split_features_rest  = torch.empty((0,) + self._features_rest.shape[1:], device=self._features_rest.device)
            split_opacity        = torch.empty((0, 1), device=self._opacity.device)
            split_sigma          = torch.empty((0, 1), device=self._sigma.device)
            split_mask           = torch.empty((0, 1), device=self._mask.device)
            split_mask           = torch.empty((0, 1), device=self._mask.device)
            split_edge_control_points = torch.empty((0,) + self._edge_control_points.shape[1:], device=self._edge_control_points.device)
            split_delta          = torch.empty((0, 1), device=self._delta.device)


        num_small = small_indices.shape[0]
        if num_small > 0:
            (clone_triangles_points,
            clone_features_dc,
            clone_features_rest,
            clone_opacity,
            clone_sigma,
            clone_mask,
            clone_edge_control_points,
            clone_delta) = self._update_params_small(small_indices)

        else:
            clone_triangles_points  = torch.empty((0, 3, 3),   device=self._triangles_points.device)
            clone_features_dc    = torch.empty((0,) + self._features_dc.shape[1:],   device=self._features_dc.device)
            clone_features_rest  = torch.empty((0,) + self._features_rest.shape[1:], device=self._features_rest.device)
            clone_opacity        = torch.empty((0, 1), device=self._opacity.device)
            clone_sigma          = torch.empty((0, 1), device=self._sigma.device)
            clone_mask           = torch.empty((0, 1), device=self._mask.device)
            clone_edge_control_points = torch.empty((0,) + self._edge_control_points.shape[1:], device=self._edge_control_points.device)
            clone_delta          = torch.empty((0, 1), device=self._delta.device)

        new_triangles_points = torch.cat([split_triangles_points, clone_triangles_points], dim=0)
        new_features_dc   = torch.cat([split_features_dc,   clone_features_dc],   dim=0)
        new_features_rest = torch.cat([split_features_rest, clone_features_rest], dim=0)
        new_opacity       = torch.cat([split_opacity,       clone_opacity],       dim=0)
        new_sigma         = torch.cat([split_sigma,         clone_sigma],         dim=0)
        new_mask          = torch.cat([split_mask,          clone_mask],          dim=0)
        new_edge_control_points = torch.cat([split_edge_control_points, clone_edge_control_points], dim=0)
        new_delta         = torch.cat([split_delta,         clone_delta],         dim=0)

        self.densification_postfix(new_triangles_points, new_features_dc, new_features_rest, new_opacity, new_sigma, new_mask, new_edge_control_points, new_delta)
        self.replace_tensors_to_optimizer(inds=add_idx)

        mask = torch.zeros(self._opacity.shape[0], dtype=torch.bool)
        mask[add_idx] = True
        mask[torch.nonzero(dead_mask, as_tuple=True)] = True
        self.prune_points(mask)

        self.triangle_area = torch.zeros((self.get_triangles_points.shape[0]), device="cuda")
        self.image_size = torch.zeros((self.get_triangles_points.shape[0]), device="cuda")
        self.importance_score = torch.zeros((self.get_triangles_points.shape[0]), device="cuda")

    def remove_final_points(self, mask):
        self.prune_points(mask)
        self.triangle_area = torch.zeros((self.get_triangles_points.shape[0]), device="cuda")
        self.image_size = torch.zeros((self.get_triangles_points.shape[0]), device="cuda")
        self.importance_score = torch.zeros((self.get_triangles_points.shape[0]), device="cuda")


    def reset_opacity(self, sigma_reset):
        opacities_new = inverse_sigmoid(torch.min(self.get_opacity, torch.ones_like(self.get_opacity)*sigma_reset))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]


    def get_attributes_by_indices(self, indices):
        return {
            "triangles_points": self._triangles_points[indices].detach().clone(),
            "sigma": self._sigma[indices].detach().clone(),
            "features_dc": self._features_dc[indices].detach().clone(),
            "features_rest": self._features_rest[indices].detach().clone(),
            "opacity": self._opacity[indices].detach().clone(),
            "triangle_area": self.triangle_area[indices].detach().clone() if hasattr(self, 'triangle_area') else None,
            "mask": self._mask[indices].detach().clone() if hasattr(self, '_mask') else None
        }

    def get_model_by_indices(self, indices):
        new_model = TriangleModel(self.max_sh_degree, n_subdivisions=self.n_edge_subdivisions)

        new_model._triangles_points = self._triangles_points[indices].detach().clone()
        new_model._sigma = self._sigma[indices].detach().clone()
        new_model._features_dc = self._features_dc[indices].detach().clone()
        new_model._features_rest = self._features_rest[indices].detach().clone()
        new_model._opacity = self._opacity[indices].detach().clone()
        new_model.active_sh_degree = self.active_sh_degree

        if hasattr(self, '_mask') and self._mask is not None:
            new_model._mask = self._mask[indices].detach().clone()

        num_points_per_triangle = []
        for i in range(new_model._triangles_points.size(0)):
            num_points_per_triangle.append(new_model._triangles_points[i].shape[0])

        tensor_num_points_per_triangle = torch.tensor(num_points_per_triangle, dtype=torch.int, device='cuda:0')
        cumsum_of_points_per_triangle = torch.cumsum(torch.nn.functional.pad(tensor_num_points_per_triangle, (1,0), value=0), 0, dtype=torch.int)[:-1]
        number_of_points = new_model._triangles_points.shape[0]

        new_model._num_points_per_triangle = tensor_num_points_per_triangle
        new_model._cumsum_of_points_per_triangle = cumsum_of_points_per_triangle
        new_model._number_of_points = number_of_points

        new_model.max_scaling = torch.zeros((number_of_points), dtype=torch.float, device="cuda")
        new_model.max_radii2D = torch.zeros((number_of_points), dtype=torch.float, device="cuda")
        new_model.max_density_factor = torch.zeros((number_of_points), dtype=torch.float, device="cuda")
        new_model.denom = torch.zeros((number_of_points, 1), device="cuda")

        return new_model
