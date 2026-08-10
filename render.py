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
from scene import Scene
import os
from tqdm import tqdm
from os import makedirs
from triangle_renderer import render
import torchvision
from utils.general_utils import safe_state
from utils.render_utils import save_img_u8, save_img_f32
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from triangle_renderer import TriangleModel

def render_set(model_path, name, iteration, views, triangles, pipeline, background):
    render_path = os.path.join(model_path, name, "ours_{}".format(iteration), "renders")
    gts_path = os.path.join(model_path, name, "ours_{}".format(iteration), "gt")
    depth_path = os.path.join(model_path, name, "ours_{}".format(iteration), "depth")
    normals_path = os.path.join(model_path, name, "ours_{}".format(iteration), "normals")

    makedirs(render_path, exist_ok=True)
    makedirs(gts_path, exist_ok=True)
    makedirs(depth_path, exist_ok=True)
    makedirs(normals_path, exist_ok=True)

    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        result = render(view, triangles, pipeline, background)
        rendering = result["render"]
        gt = view.original_image[0:3, :, :]
        torchvision.utils.save_image(rendering, os.path.join(render_path, '{0:05d}'.format(idx) + ".png"))
        torchvision.utils.save_image(gt, os.path.join(gts_path, '{0:05d}'.format(idx) + ".png"))

        # Save surface depth map as float32 TIFF
        surf_depth = result["surf_depth"]  # [1, H, W]
        save_img_f32(surf_depth[0].cpu().numpy(), os.path.join(depth_path, '{0:05d}'.format(idx) + ".tiff"))

        # Save rendered normal map
        rend_normal = result["rend_normal"]  # [3, H, W] in [-1, 1]
        normal_vis = (rend_normal * 0.5 + 0.5).clamp(0, 1)
        save_img_u8(normal_vis.permute(1, 2, 0).cpu().numpy(), os.path.join(normals_path, '{0:05d}'.format(idx) + ".png"))

def render_sets(dataset : ModelParams, iteration : int, pipeline : PipelineParams, skip_train : bool, skip_test : bool):
    with torch.no_grad():
        triangles = TriangleModel(dataset.sh_degree, n_subdivisions=dataset.n_subdivisions)
        scene = Scene(args=dataset,
                  triangles=triangles,
                  init_opacity=None,
                  init_size=None,
                  nb_points=None,
                  set_sigma=None,
                  no_dome=False,
                  load_iteration=args.iteration,
                  shuffle=False)

        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        if not skip_train:
             render_set(dataset.model_path, "train", scene.loaded_iter, scene.getTrainCameras(), triangles, pipeline, background)

        if not skip_test:
             render_set(dataset.model_path, "test", scene.loaded_iter, scene.getTestCameras(), triangles, pipeline, background)

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--enable_delta", dest="disable_delta", action="store_false",
                        help="Enable learnable corner rounding (delta) to reproduce the paper; delta is disabled by default for a faster variant.")
    args = get_combined_args(parser)
    print("Rendering " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    render_sets(model.extract(args), args.iteration, pipeline.extract(args), args.skip_train, args.skip_test)