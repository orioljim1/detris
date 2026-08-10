@echo off

cd submodules\diff-detris-rasterization

:: Delete build and egg-info folders if they exist
if exist build rmdir /s /q build
if exist diff_detris_rasterization.egg-info rmdir /s /q diff_detris_rasterization.egg-info

pip install .

cd ..\..
