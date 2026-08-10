#!/bin/bash

cd submodules/diff-detris-rasterization/

# # Delete the build, diff_detris_rasterization.egg-info, and dist folders if they exist
rm -rf build
rm -rf diff_detris_rasterization.egg-info

MAX_JOBS=8 pip install . --no-build-isolation

cd ..
cd ..